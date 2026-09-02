"""The evidence graph and the HyPE channel.

Both are additive: they offer more candidates to a retrieval that already
works, and neither may become a source of claims. Every test here names the
failure it exists to prevent, and the two that matter most are the ones about
what may not become evidence -- a hypothetical question is generated text, and
the graph is a derived index, and neither has any business in a prompt.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dmm.generation.metadata import RISK_DOMAINS, load_policy
from dmm.ingestion.hype import (
    HypeCache,
    HypeGenerator,
    question_identifier,
    questions_from,
)
from dmm.retrieval.evidence_graph import (
    DomainVocabulary,
    EvidenceGraph,
    GraphFact,
    entity_identifier,
    facts_from_payloads,
    vocabulary_from_policy,
)
from dmm.retrieval.hybrid_retriever import HybridRetriever
from tests.conftest import ScriptedLLM

SHIPPED_POLICY = load_policy(
    Path(__file__).resolve().parents[1] / "config" / "metadata_objectives.yaml"
)


@pytest.fixture
def vocabulary() -> DomainVocabulary:
    return DomainVocabulary(
        {
            "hematologic": {"erythrocytosis": ("hematocrit", "polycythemia")},
            "hepatic": {"hepatotoxicity": ("hepatotoxicity", "liver enzymes")},
            "renal": {"kidney_injury": ("kidney damage", "creatinine")},
        }
    )


@pytest.fixture
def graph(tmp_path: Path) -> EvidenceGraph:
    instance = EvidenceGraph(tmp_path / "graph.sqlite3")
    yield instance
    instance.close()


# -- the ontology maps concepts, never compounds ------------------------------
def test_a_concept_maps_to_a_domain_whatever_compound_names_it(vocabulary, graph):
    """The mapping is about wording, not about any compound's risk.

    `fact_domains` says "this fact mentions a concept this domain covers". If it
    were read as "this compound has this risk" the graph would be asserting
    pharmacology out of a spelling table, which is the one thing every
    vocabulary in this repository is written not to do.
    """
    graph.add(
        [
            GraphFact(fact_id="F1", entities=["trenbolone"], text="Trenbolone raises hematocrit."),
            GraphFact(fact_id="F2", entities=["boldenone"], text="Boldenone raises hematocrit."),
        ],
        vocabulary,
    )
    assert set(graph.domain_fact_ids("hematologic")) == {"F1", "F2"}
    # And the compound filter is what separates them again.
    assert graph.candidates(["Trenbolone"], "hematologic", 10) == ["F1"]
    assert graph.candidates(["Boldenone"], "hematologic", 10) == ["F2"]


def test_the_ontology_cannot_introduce_a_domain_a_consumer_has_never_seen():
    """`RISK_DOMAINS` is a closed contract and the graph reads the same file the
    extractor does, so a domain here is a domain there."""
    shipped = vocabulary_from_policy(SHIPPED_POLICY)
    assert set(shipped.domains) <= set(RISK_DOMAINS)
    assert shipped.domains, "the shipped policy should define risk domains"


def test_a_domain_link_needs_the_whole_concept_phrase(vocabulary, graph):
    """Matching goes through `term_in`, not a substring sweep.

    "liver" alone is not "liver enzymes". Half-phrase matching is how a
    vocabulary starts collecting passages that merely share a word.
    """
    graph.add(
        [
            GraphFact(fact_id="F1", text="The liver is a large organ."),
            GraphFact(fact_id="F2", text="It raises liver enzymes measurably."),
        ],
        vocabulary,
    )
    assert graph.domain_fact_ids("hepatic") == ["F2"]


def test_a_name_matches_phrase_level_not_word_by_word(vocabulary, graph):
    """Every word of a name must be present.

    OR-ing the words is what once made every passage containing "time" evidence
    about Sleepy Time, and the graph must not reintroduce it by a different
    door.
    """
    graph.add(
        [
            GraphFact(fact_id="F1", entities=["green tea extract"], text="Green tea extract raises liver enzymes."),
            GraphFact(fact_id="F2", entities=["tea"], text="Tea raises liver enzymes."),
        ],
        vocabulary,
    )
    assert graph.candidates(["green tea extract"], "hepatic", 10) == ["F1"]


def test_a_spelling_variant_of_a_name_still_matches(vocabulary, graph):
    """`IGF-1` and `IGF1` index differently and must still find each other."""
    graph.add(
        [GraphFact(fact_id="F1", entities=["IGF1"], text="IGF1 and creatinine were measured.")],
        vocabulary,
    )
    assert graph.candidates(["IGF-1"], "renal", 10) == ["F1"]


def test_a_fact_the_domain_does_not_cover_is_never_a_candidate(vocabulary, graph):
    graph.add(
        [GraphFact(fact_id="F1", entities=["trenbolone"], text="Trenbolone binds the androgen receptor.")],
        vocabulary,
    )
    assert graph.candidates(["Trenbolone"], "hepatic", 10) == []


def test_candidates_are_ordered_by_how_much_of_the_domain_they_touch(vocabulary, graph):
    """Rank is the channel's whole contribution, so it has to be deterministic."""
    graph.add(
        [
            GraphFact(fact_id="F1", entities=["trenbolone"], text="Trenbolone raises hematocrit."),
            GraphFact(
                fact_id="F2",
                entities=["trenbolone"],
                text="Trenbolone raises hematocrit and causes polycythemia.",
            ),
        ],
        DomainVocabulary(
            {
                "hematologic": {
                    "erythrocytosis": ("hematocrit",),
                    "blood_viscosity": ("polycythemia",),
                }
            }
        ),
    )
    assert graph.candidates(["Trenbolone"], "hematologic", 10) == ["F2", "F1"]


def test_rebuilding_a_source_replaces_its_rows(vocabulary, graph):
    """A re-extracted source must not leave its old facts behind as candidates."""
    graph.add(
        [GraphFact(fact_id="F1", source_id="v1", entities=["tren"], text="Tren raises hematocrit.")],
        vocabulary,
    )
    graph.forget_sources(["v1"])
    assert graph.counts()["facts"] == 0
    assert graph.candidates(["tren"], "hematologic", 10) == []


def test_the_graph_is_built_from_stored_payloads(vocabulary, graph):
    """No re-extraction: the entity labels are already on every fact point."""
    payloads = [
        {
            "fact_id": "F1",
            "source_id": "v1",
            "chunk_id": "c1",
            "category": "adverse_effect",
            "entities": ["trenbolone", "hematocrit"],
            "text": "Trenbolone raises hematocrit.",
        }
    ]
    graph.add(facts_from_payloads(payloads), vocabulary)
    assert graph.candidates(["Trenbolone"], "hematologic", 10) == ["F1"]
    assert graph.counts()["entities"] == 2


def test_entity_ids_collapse_punctuation_but_nothing_more():
    """One letter separates two drugs. This may squash spelling, never distance."""
    assert entity_identifier("IGF-1") == entity_identifier("igf 1") == "igf1"
    assert entity_identifier("trenbolone") != entity_identifier("trienbolone")


# -- the channel is additive --------------------------------------------------
class _Store:
    """The smallest thing that behaves like a VectorStore for these tests."""

    def __init__(self, payloads=None, hits=None):
        self._payloads = payloads or {}
        self._hits = hits or []

    def search(self, vector, top_k):
        return self._hits[:top_k]

    def fetch(self, doc_ids):
        return {doc_id: self._payloads[doc_id] for doc_id in doc_ids if doc_id in self._payloads}


class _Hit:
    def __init__(self, doc_id, rank, payload):
        self.doc_id = doc_id
        self.rank = rank
        self.payload = payload
        self.score = 1.0


def _retriever(config, embedder, **kwargs):
    return HybridRetriever(
        embedder=embedder,
        chunk_store=_Store(),
        fact_store=kwargs.pop("fact_store", _Store()),
        chunk_index=None,
        fact_index=None,
        config=config,
        **kwargs,
    )


def test_a_hype_hit_becomes_its_parent_fact_and_never_the_question(config, embedder):
    """The failure this prevents is a generated sentence entering the evidence
    stream. A question is written by a model; a fact is what a source said.

    The mechanism is that the channel records the hit with no text at all, so
    the retriever's own hydration fetches the real fact -- there is nothing for
    the question to be mistaken for.
    """
    fact_payload = {
        "fact_id": "F1",
        "text": "Trenbolone raises hematocrit.",
        "source_id": "v1",
        "source_type": "transcript",
    }
    questions = _Store(
        hits=[
            _Hit(
                "F1:hype:0",
                0,
                {"kind": "hype", "parent_fact_id": "F1", "question": "Does trenbolone raise hematocrit?"},
            )
        ]
    )
    retriever = _retriever(
        config,
        embedder,
        fact_store=_Store(payloads={"F1": fact_payload}),
        hype_store=questions,
    )
    run = retriever.retrieve(["hematocrit"], aliases=["Trenbolone"])

    assert [item.doc_id for item in run.evidence] == ["F1"]
    item = run.evidence[0]
    assert item.text == "Trenbolone raises hematocrit."
    assert "hype" in item.channels
    blob = json.dumps(run.as_dict())
    assert "Does trenbolone raise hematocrit?" not in blob, (
        "the generated question must not appear in any artifact a stage reads"
    )


def test_a_hype_point_whose_fact_is_gone_contributes_nothing(config, embedder):
    """Evidence without provenance is worse than no evidence."""
    questions = _Store(
        hits=[_Hit("F9:hype:0", 0, {"kind": "hype", "parent_fact_id": "F9", "question": "Why?"})]
    )
    retriever = _retriever(config, embedder, fact_store=_Store(payloads={}), hype_store=questions)
    assert retriever.retrieve(["hematocrit"], aliases=["Trenbolone"]).evidence == []


def test_the_graph_channel_only_runs_for_a_named_domain(config, embedder):
    """A section's retrieval must be exactly what it was. The graph is a
    risk-domain feature and reaches nothing else."""

    class _Graph:
        def __init__(self):
            self.asked = []

        def candidates(self, terms, domain, limit):
            self.asked.append(domain)
            return ["F1"]

    fact = {"fact_id": "F1", "text": "Trenbolone raises hematocrit.", "source_id": "v1"}
    stub = _Graph()
    retriever = _retriever(
        config, embedder, fact_store=_Store(payloads={"F1": fact}), graph=stub
    )
    assert retriever.retrieve(["anything"], aliases=["Trenbolone"]).evidence == []
    assert stub.asked == [], "no domain named, no graph lookup"

    run = retriever.retrieve(["anything"], aliases=["Trenbolone"], graph_domain="hematologic")
    assert stub.asked == ["hematologic"]
    assert [item.doc_id for item in run.evidence] == ["F1"]
    assert run.evidence[0].channels == ["graph"]


def test_neither_channel_changes_retrieval_when_it_is_absent(config, embedder):
    """The regression guard. With no graph and no question store this class
    behaves exactly as it did before either existed."""
    fact = {"fact_id": "F1", "text": "Trenbolone raises hematocrit.", "source_id": "v1"}
    plain = _retriever(config, embedder, fact_store=_Store(payloads={"F1": fact}))
    assert plain.retrieve(["hematocrit"], aliases=["Trenbolone"], graph_domain="hepatic").evidence == []


# -- HyPE generation ----------------------------------------------------------
def test_a_generated_answer_is_not_accepted_as_a_question(tmp_path):
    """The prompt asks for questions; the shape is checked rather than trusted.

    An answer arriving here would be a generated *claim* one embedding away from
    the evidence stream, which is precisely what this module exists not to
    allow.
    """
    llm = ScriptedLLM(
        [
            (
                "STATEMENT:",
                {
                    "questions": [
                        "Does trenbolone raise hematocrit?",
                        "Trenbolone raises hematocrit.",
                        "short?",
                    ]
                },
            )
        ]
    )
    cache = HypeCache(tmp_path, model="m", prompt_version=1, questions_per_fact=4)
    generator = HypeGenerator(llm, model="m", cache=cache, questions_per_fact=4)
    written = generator.questions_for(
        {"fact_id": "F1", "source_id": "v1", "text": "Trenbolone raises hematocrit.", "entities": []}
    )
    assert written == ["Does trenbolone raise hematocrit?"]


def test_the_question_cache_is_invalidated_by_the_prompt_version_and_nothing_else(tmp_path):
    """Regeneration is hours of GPU. Only a deliberate version bump may cost it."""
    cache = HypeCache(tmp_path, model="m", prompt_version=1, questions_per_fact=4)
    cache.put("v1", "F1", ["Does trenbolone raise hematocrit?"])
    cache.flush()

    same = HypeCache(tmp_path, model="m", prompt_version=1, questions_per_fact=4)
    assert same.get("v1", "F1") == ["Does trenbolone raise hematocrit?"]

    bumped = HypeCache(tmp_path, model="m", prompt_version=2, questions_per_fact=4)
    assert bumped.get("v1", "F1") is None
    swapped = HypeCache(tmp_path, model="other", prompt_version=1, questions_per_fact=4)
    assert swapped.get("v1", "F1") is None


def test_a_question_point_carries_its_parent_and_is_addressed_stably():
    """Regenerating overwrites in place rather than accumulating a second copy."""
    records = questions_from(
        {"fact_id": "F1", "source_id": "v1", "chunk_id": "c1"},
        ["Does trenbolone raise hematocrit?"],
        1,
    )
    assert records[0].question_id == question_identifier("F1", 0) == "F1:hype:0"
    payload = records[0].payload()
    assert payload["parent_fact_id"] == "F1"
    assert payload["kind"] == "hype"
