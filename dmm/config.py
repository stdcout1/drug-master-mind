"""Configuration loading.

Every tunable lives here or in ``config/pipeline.yaml``. Code reads values from
the loaded :class:`Config`; it does not embed literals for chunk sizes, top-k
limits, model names, or paths.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config/pipeline.yaml")

DEFAULTS: dict[str, Any] = {
    "corpus": {
        "transcripts_dir": "transcripts",
        "ped_context": "PED.md",
        # The CMS export. Only the catalog builder reads this; everything else
        # reads the sanitised artifact under `catalog_dir`.
        "catalog_source": "raw_data.txt",
        "catalog_dir": "catalog",
        "catalog_context_dir": "drafts/catalog-context",
        # Which sources are indexed. Each is an independent corpus input.
        "index_transcripts": True,
        "index_catalog": True,
        "index_wiki": True,
        "wiki_dir": "reddit_wiki_dump/r/steroids/wiki",
        "wiki_policy": "config/wiki_sources.yaml",
    },
    "chunking": {
        "chunk_size": 1400,
        "chunk_overlap": 400,
        "min_chunk_chars": 120,
        "context_chars": 500,
    },
    "llm": {
        "provider": "ollama",
        "host": "http://localhost:11434",
        "request_timeout": 900,
        "context_window": 32768,
        "keep_alive": "30m",
        "attempts": 3,
    },
    "embedding": {
        "provider": "ollama",
        "model": "nomic-embed-text",
        "dimensions": None,
        "batch_size": 24,
        "document_prefix": "",
        "query_prefix": "",
        "cache": True,
    },
    "storage": {
        "root": "storage",
        # Which code path scores a dense query. `qdrant` asks the store one
        # query at a time, as it always has. `matrix` reads the collection into
        # one array and scores a whole batch in a single matmul -- exact, not
        # approximate, and measured at 68.7x on the live corpus.
        #
        # It lives under `storage` and not under `retrieval` on purpose:
        # `corpus_fingerprint` covers the whole `retrieval` block, so a knob
        # there would stale every report on disk the moment it appeared.
        "dense_backend": "qdrant",
        "qdrant": {
            "mode": "local",
            "path": "storage/qdrant",
            "url": "http://localhost:6333",
            "chunk_collection": "transcript_chunks",
            "fact_collection": "atomic_facts",
            # Questions live apart from the facts they were written about, so
            # the direct fact-dense channel ranks exactly as it did before they
            # existed -- which is what makes their contribution measurable.
            "hype_collection": "fact_questions",
        },
    },
    "facts": {
        # Extraction is opt-in per run via `ingest --facts`. Left on by default
        # it turned every ordinary ingest into a multi-hour model run, which is
        # not a cost an "add these transcripts" command should be able to incur
        # silently. Facts already indexed are retrieved either way.
        "enabled": False,
        "model": "qwen3.5:4b",
        "max_facts_per_chunk": 16,
        "num_predict": 2048,
        "prompt_version": 1,
    },
    "hype": {
        # Hypothetical questions written about each fact, indexed as a second
        # retrieval representation of it. Generation is one model call per fact,
        # so it is opt-in for the same reason `facts.enabled` is: a corpus-scale
        # model run must never start as a side effect of another command.
        #
        # `scope` decides the eligible population. `domain_relevant` is every
        # fact the evidence graph has linked to at least one risk domain -- 8,475
        # of 39,652 on the current corpus -- which is the stage this exists to
        # make cheaper. `all` is a much larger job for a broader benefit.
        "enabled": False,
        "model": "qwen3.5:4b",
        "questions_per_fact": 4,
        "num_predict": 512,
        "scope": "domain_relevant",
        # Bump when the question prompt changes, so cached questions are
        # regenerated. Nothing else invalidates the cache.
        "prompt_version": 1,
    },
    "retrieval": {
        "planner_query_count": 18,
        "dense_top_k": 12,
        "lexical_top_k": 12,
        "fact_dense_top_k": 10,
        "fact_lexical_top_k": 10,
        "entity_top_k": 8,
        # Hypothetical questions written about facts. Zero, or a collection that
        # was never generated, turns the channel off.
        "hype_top_k": 10,
        # Facts the evidence graph offers for one risk domain. Beside the other
        # channel limits rather than under `metadata`, because tuning retrieval
        # should mean reading one block.
        "graph_top_k": 40,
        "fusion_k": 60,
        "final_rerank_k": 45,
        "max_coverage_iterations": 2,
        "max_queries_per_section": 70,
        "entity_boost": 0.35,
        "reused_evidence_penalty": 0.5,
        # How the per-query rankings become one evidence set. `span` allocates
        # most of the budget across the section's queries, one answer each;
        # `sum` adds each document's fusion score over every query, which ranks
        # by how generally a passage is about the compound rather than by how
        # well it answers any one question. See `select_evidence`.
        "fusion_mode": "span",
        "span_reserve": 0.6,
        # Soft cap: one source may not fill a section on its own. Relaxed rather
        # than under-filling when there is nothing else to take.
        "max_items_per_source": 8,
        # Candidates a single pass keeps for later merging, as a multiple of
        # `final_rerank_k`. Truncating to the final size before merging is what
        # made the coverage passes unable to contribute anything.
        "candidate_pool_multiplier": 4,
        "channel_weights": {
            "chunk_dense": 1.0,
            "chunk_lexical": 1.0,
            "fact_dense": 0.9,
            "fact_lexical": 0.9,
            "entity": 0.5,
            # A question about a fact is a paraphrase of it, so a match here is
            # slightly weaker than the fact's own embedding matching -- but only
            # slightly, since the point is reaching a fact whose wording the
            # query would never have matched.
            "hype": 0.85,
            # The weakest claim of any channel: this fact mentions a concept the
            # domain covers. Offered so a passage is considered, not preferred.
            "graph": 0.5,
        },
        "rerank": {"mode": "rrf", "model": "qwen3.5:4b", "batch_size": 10},
    },
    "generation": {
        "planner_model": "qwen3.5:9b",
        "coverage_model": "qwen3.5:9b",
        "organizer_model": "qwen3.5:9b",
        "writer_model": "qwen3.5:9b",
        "planner_temperature": 0.3,
        "coverage_temperature": 0.3,
        "organizer_temperature": 0.2,
        # Beside `writer_seed`, and for the same reason one step earlier: which
        # grounded details the organizer promotes varied run to run, so the plan
        # was the last stage that could not be compared against itself. Null
        # leaves Ollama to pick.
        "organizer_seed": None,
        # Naming every fact an earlier section promoted, the way the title
        # guard names every title. Ships, defaults off, and was measured off:
        # five compounds over three seeds put restatement at 78% without it and
        # 79% with it, improving 7 of 15 paired runs. Where it looked like it
        # worked it had renamed the subsections and kept the same facts, which
        # is the title guard's failure in mirror image. `replay --stated` feeds
        # it for re-measurement; this flag is what actually turns it on.
        "stated_facts": {"enabled": False},
        # The writer is the one stage whose output varies between runs of an
        # identical configuration. Zero, so a lost figure is reproducible and
        # can be attributed rather than re-rolled. Reproducibility, not the fix:
        # the plan-and-check path below has to hold at any temperature.
        "writer_temperature": 0.0,
        # Set an integer for a byte-identical rerun. Null leaves Ollama to pick.
        "writer_seed": None,
        "planner_num_predict": 1200,
        "coverage_num_predict": 1000,
        # The outline now carries grounded details with verbatim spans, which
        # is several hundred more tokens of JSON. At 2000 a full section
        # truncated mid-object, and a truncated object is not an object: the
        # whole outline fell back to a single untitled block.
        "organizer_num_predict": 4000,
        "writer_num_predict": 2600,
        "organizer_evidence_limit": 45,
        "writer_evidence_limit": 45,
        # The organizer decides structure; its exclusions are advice, not
        # deletions. Backfill tops the writer's evidence back up to the limit.
        "writer_backfill": True,
        # Which of the organizer's dispositions are eligible for that backfill,
        # in order. Everything, by default: an organizer that can drop a passage
        # from the writer's evidence is an organizer that can hide the answer,
        # and it has done exactly that. Narrow this to measure the alternative.
        "backfill_dispositions": ["reserve", "belongs_elsewhere", "irrelevant"],
        "evidence_excerpt_chars": 900,
        # The writer sometimes stops reporting and starts transcribing. It is
        # rare and it is severe: across the 56 sections with debug artifacts on
        # disk the median twelve-word overlap with the evidence block is 0.01
        # and healthy sections stay under 0.05, but a masteron `interactions`
        # section reached 0.81 -- transcript filler, mis-transcribed names and
        # four paragraphs ending mid-word on a clip marker, at a wholly normal
        # word count. Nothing looked at it before this.
        #
        # | section                      | ratio | what it reads like |
        # |------------------------------|-------|--------------------|
        # | masteron/interactions        |  0.81 | raw transcript     |
        # | equipoise/interactions       |  0.65 | raw transcript     |
        # | clenbuterol/adverse-effects  |  0.33 | mixed              |
        # | growth-hormone/overview      |  0.30 | mixed              |
        # | trenbolone/mechanism         |  0.27 | wiki prose         |
        # | 48 others                    | <0.20 | written            |
        #
        # 0.30 sits above every healthy section and below the two failures, so
        # an ordinary section never buys a second call. Copied clip markers are
        # judged separately because they are certain rather than probable.
        "transcription": {
            "repair": True,
            "repair_clipped": True,
            "max_verbatim_ratio": 0.30,
            # Above the writer's 0.0. A retry at zero on a prompt this similar
            # returns the same paragraphs, and the same paragraphs were the
            # problem.
            "temperature": 0.4,
        },
        # Post-selection hydration. A chunk is indexed small because small
        # chunks rank well; the source text stored either side of it
        # (`chunking.context_chars`) is what makes it readable once it has been
        # selected. Budgets are total characters across a whole block, spent in
        # the order items are rendered, so assigned material keeps its context
        # and a long tail gives it up instead of the prompt overflowing.
        "hydration": {
            "organizer_context_chars": 250,
            "organizer_context_budget": 14000,
            "writer_context_chars": 400,
            "writer_context_budget": 16000,
        },
        # Grounded factual commitments the organizer promotes into the plan.
        "claims": {
            "max_per_subsection": 4,
            # Share of a promoted detail's wording that must come from the
            # evidence it cites. A backstop behind span matching and numeric
            # agreement, set from the measured gap between an overreach (12%)
            # and three real paraphrases (31%, 44%, 56%). Raising it discards
            # paraphrases, which is what a paraphrase looks like to a bag of
            # words. See DEFAULT_TERM_OVERLAP in dmm/generation/grounding.py.
            "min_term_overlap": 0.25,
        },
        # When a promoted detail does not survive into the prose, revise the
        # section rather than regenerate it. Fires only on a miss.
        "claim_repair": {"enabled": True, "max_attempts": 1, "num_predict": 2600},
        # The structured-metadata stage. Low temperature because there is nothing
        # here to be creative about: the answer is a transcription of what the
        # passages say into fields.
        "metadata_model": "qwen3.5:9b",
        "metadata_temperature": 0.1,
        # The third seed, and the one with the widest spread without it: two runs
        # of the same configuration over the same corpus produced nine grounded
        # doses and three, an hour apart. Null leaves Ollama to pick.
        "metadata_seed": None,
        # The dosing pass is the large response -- a dozen entries, each with a
        # dose, a frequency, nuance lines and quoted spans. A truncated one is
        # read back from its complete prefix and reports through
        # `salvaged_json_responses`; a nonzero count means raise this.
        "metadata_num_predict": 3000,
    },
    "metadata": {
        "enabled": True,
        # Query templates and corpus spelling policy. Kept out of this file for
        # the same reason wiki page policy is: it is an editorial list about a
        # corpus, not a tunable.
        "objectives_file": "config/metadata_objectives.yaml",
        # Per objective. Larger than a section's 45 because this path is
        # recall-oriented by design: an ester that is retrieved and rejected
        # costs a line in metadata_rejected.json, and one that is never
        # retrieved cannot be recovered at any later stage.
        "retrieval_limit": 60,
        # A safety cap on the labelled union, not a cost control: prompt size is
        # bounded by `pass_evidence_limit` below, and an item that no pass can
        # cite is an item no pass can be grounded against. Sized for the number
        # of objectives: four configured plus one per risk domain, each selecting
        # up to `retrieval_limit`, and a union too small starves the later ones
        # of anything they could cite.
        "evidence_limit": 900,
        # What one extraction pass is shown, from its own objective's results.
        "pass_evidence_limit": 45,
        "max_queries_per_objective": 40,
        "hydration": {"context_chars": 250, "context_budget": 12000},
        "esters": {
            # An ester name the vocabulary does not know is promoted only when
            # this many distinct sources write it. One source cannot separate a
            # real ester from a mis-transcription; the corpus contains at least
            # one garbled example.
            "min_sources_for_unlisted": 2,
        },
        "dosing": {"max_entries": 24, "reported_text_chars": 240},
        "locality": {
            # Fact entity labels as a second substance vocabulary for the
            # compound-locality check, beside `catalog/compounds.json`.
            "use_fact_entities": True,
            "min_sources_for_entity": 2,
        },
        "risk_domains": {
            # One retrieval and one structured call per defined domain, per
            # compound. Off means the field renders empty, which reads as "this
            # document records none" like every other empty array here.
            "enabled": True,
            # A domain pass reads a narrower window and less surrounding context
            # than the four recall-critical objectives, and both numbers were
            # chosen by measurement rather than by taste. On trenbolone, against
            # the passages the previous run's domains were actually grounded on
            # (`work/risk_domain_window.py`, no model calls):
            #
            #   window  hydration  prompt chars  cited passages retained
            #   45      12000      699,662       37 of 37   (the baseline)
            #   45       6000      591,029       37 of 37
            #   36       6000      485,837       36 of 37
            #   30       6000      421,630       32 of 37
            #   24       6000      355,003       29 of 37
            #
            # 24 was the first guess and it is the wrong one: another 18% off the
            # prompt costs a fifth of the evidence the domains were grounded on.
            # 36 is where the curve turns -- 31% smaller for one passage.
            #
            # The window is narrowed, never the retrieval: `retrieval_limit`
            # still returns 60 candidates per domain, so nothing is un-findable
            # that was findable before.
            "pass_evidence_limit": 36,
            # Halving this drops no items at all -- membership does not depend on
            # hydration -- and is 16% of the prompt at a 36-item window. What it
            # does drop is rendered context around the tail items, which the
            # retention measure above cannot see; a domain concern is normally
            # stated in the passage rather than beside it, which is the argument
            # for spending less here than a dosing pass does.
            "hydration": {"context_chars": 250, "context_budget": 6000},
            "graph": {
                # Off, and measured off rather than assumed off. The EvidenceGraph
                # offers facts already linked to this compound and this domain as
                # extra candidates, and on the current corpus it changes nothing:
                # trenbolone retained 36 of 37 cited passages without it and 35
                # with it, and clenbuterol and liothyronine were identical either
                # way. It rescued no passage that the other channels missed.
                #
                # The likely reason is corpus coverage rather than the idea: only
                # 8,475 of 39,652 indexed facts carry any risk-domain wording, and
                # the fact corpus itself covers the wiki and catalog fully but
                # only 39 of 330 transcripts (TODO item 6). The graph cannot link
                # what was never extracted.
                #
                # Turn it on and re-measure with `work/risk_domain_window.py`
                # after a larger fact extraction. The cost of it being wrong is
                # real: the channel claims a slot in the span allocation like any
                # other query, so an unhelpful candidate displaces a useful one.
                "enabled": False,
            },
        },
    },
    "report": {
        "sections_file": "config/report_sections.yaml",
        # Kept separate from `drafts/` so this route never overwrites a draft
        # produced by the earlier one; the two can be compared side by side.
        "output_dir": "drafts/rag",
        "dossier_dir": "drafts/rag/source-dossiers",
        "inline_evidence_ids": False,
    },
    "bulk": {
        "ledger": "drafts/rag/bulk-ledger.jsonl",
        # Injection Supplies are sharps containers and alcohol pads, not drugs.
        "categories_excluded": ["Injection Supplies"],
        "skip_variants": True,
        # Tens of GB of artifacts otherwise: ~10 files per section per compound.
        "debug": False,
        "abort_after_consecutive_failures": 5,
        "probe_top_k": 80,
        "evidence_floor": {"min_items": 10, "min_distinct_sources": 3},
    },
    "debug": {
        "save_intermediate_results": True,
        "dir": "debug",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class SectionSpec:
    """One top-level report section.

    Subsection structure is deliberately absent: the organizer derives it from
    retrieved evidence so it can differ per compound.
    """

    id: str
    heading: str
    objective: str
    seeds_drug_context: bool = False
    # Deterministic baseline queries, run in addition to whatever the planner
    # produces, so a section still retrieves when the planner model misbehaves.
    seed_queries: tuple[str, ...] = ()


@dataclass
class Config:
    data: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None
    root: Path = field(default_factory=Path)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        value = self.get(dotted, _MISSING)
        if value is _MISSING:
            raise KeyError(f"missing configuration key: {dotted}")
        return value

    def resolve(self, dotted: str, default: Any = None) -> Path:
        """Resolve a configured path relative to the repository root."""
        value = self.get(dotted, default)
        if value is None:
            raise KeyError(f"missing path configuration: {dotted}")
        candidate = Path(value)
        return candidate if candidate.is_absolute() else self.root / candidate

    # -- derived storage locations ---------------------------------------
    @property
    def storage_root(self) -> Path:
        return self.resolve("storage.root", "storage")

    @property
    def bm25_dir(self) -> Path:
        return self.storage_root / "bm25"

    @property
    def evidence_graph_path(self) -> Path:
        """Fact/entity/domain edges, derived from the indexed facts.

        Derived like the lexical index: rebuilt from the corpus rather than
        being a record of its own, so losing it costs a rebuild and never a
        model call.
        """
        return self.storage_root / "evidence-graph.sqlite3"

    @property
    def hype_dir(self) -> Path:
        """Cached hypothetical questions, keyed the way facts are."""
        return self.storage_root / "hype"

    @property
    def facts_dir(self) -> Path:
        return self.storage_root / "facts"

    @property
    def manifest_path(self) -> Path:
        return self.storage_root / "manifest.json"

    @property
    def embedding_cache_path(self) -> Path:
        return self.storage_root / "embedding-cache.sqlite3"

    def sections(self) -> list[SectionSpec]:
        path = self.resolve("report.sections_file", "config/report_sections.yaml")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        specs: list[SectionSpec] = []
        for item in raw.get("sections", []):
            specs.append(
                SectionSpec(
                    id=str(item["id"]),
                    heading=str(item["heading"]),
                    objective=" ".join(str(item["objective"]).split()),
                    seeds_drug_context=bool(item.get("seeds_drug_context", False)),
                    seed_queries=tuple(
                        str(query) for query in (item.get("seed_queries") or []) if str(query).strip()
                    ),
                )
            )
        if not specs:
            raise ValueError(f"no sections defined in {path}")
        return specs


_MISSING = object()


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load configuration, layering YAML then explicit overrides over defaults."""
    root = Path(os.environ.get("DMM_ROOT", ".")).resolve()
    config_path = path or (root / DEFAULT_CONFIG_PATH)
    data = copy.deepcopy(DEFAULTS)
    if config_path and Path(config_path).is_file():
        loaded = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        data = _deep_merge(data, loaded)
    else:
        config_path = None
    if overrides:
        data = _deep_merge(data, overrides)
    return Config(data=data, path=Path(config_path) if config_path else None, root=root)
