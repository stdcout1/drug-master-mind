"""A lightweight graph over the atomic facts, for risk-domain candidates.

This is not GraphRAG. There are no community summaries, no graph-walking
retriever, no second extraction pass over the corpus, and no server. It is a
SQLite index over facts that already exist, and it answers exactly one question:

    which facts already linked to this compound are also linked to this risk
    domain's concepts?

The answer is a list of *candidates*. The graph is never evidence: the facts it
names are evidence, retrieved from the fact store with their ordinary
provenance, and they enter a retrieval run as one more channel whose hits the
existing fusion and span allocation rank alongside every other channel's. A
candidate that nothing else agrees with can still lose its slot, and that is
intended -- this widens the pool the tuned selection chooses from, it does not
choose.

Why it exists: a risk-domain pass reads a narrow window, and a fact that answers
"does this compound affect the kidneys" can sit just outside it because the
domain's query phrasing and the fact's wording do not meet. The fact's own
entity labels -- written at extraction time, already stored on every fact point
-- name what it is about, and the concern vocabulary already says which concepts
belong to which domain. Joining those two is free, deterministic, and needs no
model call.

**The domain mapping never asserts a compound has a risk.** `fact_domains` says
"this fact mentions a concept this domain covers", which is a statement about
wording. Whether the compound actually has that concern is decided where it has
always been decided: by the extraction pass reading the passage and by the
grounding gates checking what it wrote.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# The corpus tokenizer, so an entity is split the same way a query is: `IGF-1`
# stays whole and also emits `igf`, `1` and `igf1`.
from dmm.retrieval.text import token_groups, tokenize

SCHEMA_VERSION = 1


@dataclass
class GraphFact:
    """One fact's row set, as the graph stores it."""

    fact_id: str
    source_id: str = ""
    chunk_id: str = ""
    category: str = ""
    entities: list[str] = field(default_factory=list)
    text: str = ""


class DomainVocabulary:
    """Concept-to-domain lookup, built from the concern spellings already in
    ``config/metadata_objectives.yaml``.

    Deliberately not a second ontology file. The concern lists are the
    vocabulary grounding already checks an emitted concern against, so a concept
    that maps a fact to `cardiovascular` here is a concept some concern under
    `cardiovascular` can also accept -- which is what stops the graph offering
    candidates for a claim no pass could ever ground.

    Matching goes through the same ``term_in`` every other vocabulary check in
    this repository uses, so it inherits the boundary rules the project already
    paid to learn: `mg` does not match inside `mgcl`, `20mg` counts as writing
    the unit, and `i.u.` is the same word as `iu`.
    """

    def __init__(self, risk_domains: Mapping[str, Mapping[str, Sequence[str]]]) -> None:
        # token -> [(domain, concern, spelling)]. A spelling is indexed under
        # every one of its tokens, and a fact is only tested against spellings
        # sharing a token with it. `term_in` requires the whole phrase, so every
        # token of a matching spelling is present in the text -- which makes this
        # filter incapable of missing a match while cutting the work from every
        # spelling to a handful.
        self._by_token: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        self.domains: tuple[str, ...] = tuple(risk_domains)
        for domain, concerns in risk_domains.items():
            for concern, spellings in (concerns or {}).items():
                for spelling in spellings or ():
                    tokens = tokenize(spelling)
                    if not tokens:
                        continue
                    for token in set(tokens):
                        self._by_token[token].append((domain, concern, spelling))

    def assign(self, text: str, entities: Sequence[str] = ()) -> list[tuple[str, str]]:
        """Every (domain, concern) whose wording this fact carries."""
        from dmm.generation.metadata_grounding import term_in

        haystack = " ".join([text, *entities]).strip()
        if not haystack:
            return []
        present = set(tokenize(haystack))
        seen: set[tuple[str, str, str]] = set()
        found: list[tuple[str, str]] = []
        recorded: set[tuple[str, str]] = set()
        for token in present:
            for candidate in self._by_token.get(token, ()):
                if candidate in seen:
                    continue
                seen.add(candidate)
                domain, concern, spelling = candidate
                if (domain, concern) in recorded:
                    continue
                if term_in(spelling, haystack):
                    recorded.add((domain, concern))
                    found.append((domain, concern))
        return sorted(found)


class EvidenceGraph:
    """SQLite storage for the fact/entity/domain edges.

    Plain ``sqlite3``, following ``EmbeddingCache`` in
    ``dmm/models/embeddings.py``. Nothing here needs traversal beyond two joins,
    so there is no graph library and no pickle: an opaque serialisation would
    make the one artifact that answers "why was this fact offered" unreadable.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS entities (
                entity_id TEXT PRIMARY KEY,
                canonical_name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS facts (
                fact_id TEXT PRIMARY KEY,
                source_id TEXT,
                chunk_id TEXT,
                category TEXT
            );
            CREATE TABLE IF NOT EXISTS fact_entities (
                fact_id TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                PRIMARY KEY (fact_id, entity_id)
            );
            CREATE TABLE IF NOT EXISTS fact_terms (
                fact_id TEXT NOT NULL,
                term TEXT NOT NULL,
                PRIMARY KEY (fact_id, term)
            );
            CREATE TABLE IF NOT EXISTS fact_domains (
                fact_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                concern TEXT NOT NULL,
                PRIMARY KEY (fact_id, domain, concern)
            );
            CREATE INDEX IF NOT EXISTS fact_terms_term ON fact_terms (term);
            CREATE INDEX IF NOT EXISTS fact_domains_domain ON fact_domains (domain);
            CREATE INDEX IF NOT EXISTS facts_source ON facts (source_id);
            """
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        self._conn.commit()

    # -- writing ----------------------------------------------------------
    def clear(self) -> None:
        for table in ("facts", "fact_entities", "fact_terms", "fact_domains", "entities"):
            self._conn.execute(f"DELETE FROM {table}")
        self._conn.commit()

    def forget_sources(self, source_ids: Iterable[str]) -> None:
        """Drop every row belonging to these sources, so a re-add replaces."""
        ids = [str(source_id) for source_id in source_ids if source_id]
        if not ids:
            return
        for start in range(0, len(ids), 400):
            window = ids[start : start + 400]
            placeholders = ",".join("?" * len(window))
            rows = self._conn.execute(
                f"SELECT fact_id FROM facts WHERE source_id IN ({placeholders})", window
            ).fetchall()
            self._forget_facts([row[0] for row in rows])
        self._conn.commit()

    def _forget_facts(self, fact_ids: Sequence[str]) -> None:
        for start in range(0, len(fact_ids), 400):
            window = fact_ids[start : start + 400]
            placeholders = ",".join("?" * len(window))
            for table in ("facts", "fact_entities", "fact_terms", "fact_domains"):
                self._conn.execute(
                    f"DELETE FROM {table} WHERE fact_id IN ({placeholders})", window
                )

    def add(self, facts: Iterable[GraphFact], vocabulary: DomainVocabulary) -> dict[str, int]:
        """Insert or replace rows for these facts. Never calls a model."""
        added = 0
        domain_rows = 0
        for fact in facts:
            if not fact.fact_id:
                continue
            entities = [" ".join(str(entity).split()) for entity in fact.entities if str(entity).strip()]
            self._conn.execute(
                "INSERT OR REPLACE INTO facts (fact_id, source_id, chunk_id, category)"
                " VALUES (?, ?, ?, ?)",
                (fact.fact_id, fact.source_id, fact.chunk_id, fact.category),
            )
            terms: set[str] = set()
            for entity in entities:
                entity_id = entity_identifier(entity)
                if not entity_id:
                    continue
                self._conn.execute(
                    "INSERT OR IGNORE INTO entities (entity_id, canonical_name) VALUES (?, ?)",
                    (entity_id, entity.lower()),
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO fact_entities (fact_id, entity_id) VALUES (?, ?)",
                    (fact.fact_id, entity_id),
                )
                terms.update(tokenize(entity))
            # The fact's own wording as well as its labels. An extractor that
            # wrote "raises hematocrit" into the statement and labelled the fact
            # only with the compound is the common shape, and a compound-only
            # label would make that fact unreachable by name.
            terms.update(tokenize(fact.text))
            for term in terms:
                self._conn.execute(
                    "INSERT OR IGNORE INTO fact_terms (fact_id, term) VALUES (?, ?)",
                    (fact.fact_id, term),
                )
            for domain, concern in vocabulary.assign(fact.text, entities):
                self._conn.execute(
                    "INSERT OR IGNORE INTO fact_domains (fact_id, domain, concern)"
                    " VALUES (?, ?, ?)",
                    (fact.fact_id, domain, concern),
                )
                domain_rows += 1
            added += 1
        self._conn.commit()
        return {"facts": added, "domain_links": domain_rows}

    # -- reading ----------------------------------------------------------
    def candidates(self, terms: Sequence[str], domain: str, limit: int) -> list[str]:
        """Facts naming one of ``terms`` and carrying ``domain`` wording.

        Ordered by how many of the domain's concerns a fact touches, then by
        fact id so a run is reproducible. The order is the channel's rank, and
        rank is all it contributes -- the score comes from the retriever's
        fusion constant like every other channel's.
        """
        if limit <= 0 or not domain or not terms:
            return []
        in_domain = {
            row[0]: row[1]
            for row in self._conn.execute(
                "SELECT fact_id, COUNT(DISTINCT concern) FROM fact_domains"
                " WHERE domain = ? GROUP BY fact_id",
                (domain,),
            )
        }
        if not in_domain:
            return []
        named = self._facts_naming(terms)
        matched = [fact_id for fact_id in named if fact_id in in_domain]
        matched.sort(key=lambda fact_id: (-in_domain[fact_id], fact_id))
        return matched[:limit]

    def _facts_naming(self, terms: Sequence[str]) -> set[str]:
        """Facts whose entity labels or wording contain a whole term.

        Phrase-level, like ``BM25Index.documents_containing``: every word of a
        name must be present. OR-ing the words is what once made every passage
        containing "time" evidence about Sleepy Time.
        """
        found: set[str] = set()
        for term in terms:
            matched: set[str] | None = None
            for variants in token_groups(term):
                # One word of the name, in every spelling it indexes under.
                # `IGF-1` stores {igf-1, igf, 1, igf1} and `IGF1` stores
                # {igf1, igf, 1}, so demanding every variant would miss the
                # second spelling entirely -- which is why the groups stay
                # grouped here exactly as they do in `documents_containing`.
                here: set[str] = set()
                for variant in variants:
                    here |= {
                        row[0]
                        for row in self._conn.execute(
                            "SELECT fact_id FROM fact_terms WHERE term = ?", (variant,)
                        )
                    }
                if not here:
                    matched = None
                    break
                matched = here if matched is None else matched & here
                if not matched:
                    break
            if matched:
                found |= matched
        return found

    def counts(self) -> dict[str, int]:
        def count(table: str) -> int:
            return int(self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

        return {
            "facts": count("facts"),
            "entities": count("entities"),
            "domain_links": count("fact_domains"),
            "facts_with_a_domain": int(
                self._conn.execute("SELECT COUNT(DISTINCT fact_id) FROM fact_domains").fetchone()[0]
            ),
        }

    def domain_fact_ids(self, domain: str = "") -> list[str]:
        """Every fact linked to a domain, or to any domain when unnamed.

        This is the eligible population for HyPE generation: a question written
        for a fact no risk domain covers cannot help the stage this exists to
        make cheaper.
        """
        if domain:
            rows = self._conn.execute(
                "SELECT DISTINCT fact_id FROM fact_domains WHERE domain = ? ORDER BY fact_id",
                (domain,),
            )
        else:
            rows = self._conn.execute(
                "SELECT DISTINCT fact_id FROM fact_domains ORDER BY fact_id"
            )
        return [row[0] for row in rows]

    def close(self) -> None:
        self._conn.close()


def entity_identifier(name: str) -> str:
    """A stable id for an entity label.

    Squashed to alphanumerics so ``IGF-1``, ``igf 1`` and ``IGF‑1`` are one
    entity. Deliberately no fuzzier than that: one letter separates two drugs,
    and this repository has already paid for treating a near-spelling as a
    match.
    """
    return "".join(character for character in name.lower() if character.isalnum())


def facts_from_payloads(payloads: Iterable[Mapping[str, Any]]) -> list[GraphFact]:
    """Graph rows from stored fact payloads, so building needs no extraction."""
    facts: list[GraphFact] = []
    for payload in payloads:
        fact_id = str(payload.get("fact_id") or "")
        if not fact_id:
            continue
        entities = payload.get("entities")
        facts.append(
            GraphFact(
                fact_id=fact_id,
                source_id=str(payload.get("source_id") or ""),
                chunk_id=str(payload.get("chunk_id") or ""),
                category=str(payload.get("category") or ""),
                entities=[str(item) for item in entities] if isinstance(entities, list) else [],
                text=str(payload.get("text") or ""),
            )
        )
    return facts


def vocabulary_from_policy(policy: Any) -> DomainVocabulary:
    """The concern spellings already loaded from ``metadata_objectives.yaml``."""
    return DomainVocabulary(
        {
            domain: dict(spec.concerns)
            for domain, spec in (getattr(policy, "risk_domains", {}) or {}).items()
        }
    )


def open_graph(config) -> EvidenceGraph | None:
    """The graph for this configuration, or ``None`` when there is not one yet.

    Absent means the channel does not run, never that retrieval fails. A corpus
    with no facts extracted has no graph and must still produce reports.
    """
    path = config.evidence_graph_path
    if not path.is_file():
        return None
    return EvidenceGraph(path)
