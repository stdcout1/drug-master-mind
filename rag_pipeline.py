#!/usr/bin/env python3
"""Local RAG pipeline: index the transcript corpus, generate drug reports.

    python rag_pipeline.py ingest transcripts/
    python rag_pipeline.py report metformin

Everything runs locally. Generation and embedding go through Ollama, the vector
store is an embedded Qdrant database under ``storage/``, and lexical search is a
local BM25 index. No hosted API key is required at any point.

This is a separate entry point from ``pipeline.py``, which remains the download
and transcription program and is not modified by this route.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from dmm import catalog as catalog_module
from dmm.config import load_config
from dmm.debug import DebugWriter, slugify
from dmm.generation.bulk import BulkRunner
from dmm.generation.report_builder import ReportBuilder
from dmm.ingestion.indexer import Indexer, load_indexes, load_manifest
from dmm.models.embeddings import Embedder
from dmm.models.ollama_client import LocalLLM
from dmm.retrieval.evidence_graph import open_graph
from dmm.retrieval.hybrid_retriever import Evidence, HybridRetriever
from dmm.retrieval.store import chunk_store, fact_store, hype_store, open_client


def build_retriever(config, *, embedder, chunks, facts, chunk_index, fact_index, client):
    """The retriever with every channel that is actually available.

    The HyPE collection and the evidence graph are both optional and both
    absent on a corpus that has never generated them, in which case this is
    exactly the retriever this pipeline has always built. Neither is required
    for a report.

    **The HyPE channel is gated on `hype.enabled`, not on the collection
    existing**, and that is the difference between a measured feature and a
    silent regression. Generation is resumable and therefore usually partial,
    and a partial question index is not a neutral channel: it can only lift the
    facts that happen to have questions, so it systematically favours whichever
    slice was generated first. Measured on trenbolone with questions for 99 of
    39,652 facts, turning it on dropped retained cited passages from 36 to 28.
    Enable it when the eligible population is covered, not when the collection
    appears.
    """
    questions = hype_store(client, config)
    use_questions = bool(config.get("hype.enabled", False)) and questions.exists()
    graph = open_graph(config) if config.get("metadata.risk_domains.graph.enabled", False) else None
    return HybridRetriever(
        embedder=embedder,
        chunk_store=chunks,
        fact_store=facts if facts.exists() else None,
        chunk_index=chunk_index,
        fact_index=fact_index,
        hype_store=questions if use_questions else None,
        graph=graph,
        config=config,
    )


def _parse_override(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise argparse.ArgumentTypeError(f"--set expects key=value, got {item!r}")
    key, raw = item.split("=", 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key.strip(), value


def _nest(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for dotted, value in pairs:
        node = overrides
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return overrides


def build_config(args: argparse.Namespace):
    overrides = _nest([_parse_override(item) for item in (args.set or [])])
    return load_config(Path(args.config) if args.config else None, overrides)


def resolve_aliases(config, drug: str, slug: str, explicit: Sequence[str]) -> list[str]:
    """Aliases come from the CLI plus the existing catalog-context records."""
    aliases: list[str] = [item.strip() for item in explicit if item.strip()]
    # Only the safe `aliases` list is read. Terms in `ambiguous_aliases` are
    # claimed by more than one compound and would drag another compound's
    # passages into this report through the entity channel.
    catalog = config.resolve("corpus.catalog_context_dir", "drafts/catalog-context") / f"{slug}.json"
    if catalog.is_file():
        try:
            record = json.loads(catalog.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            record = {}
        for value in record.get("aliases") or []:
            if isinstance(value, str) and value.strip():
                aliases.append(value.strip())
        name = record.get("name")
        if isinstance(name, str) and name.strip():
            aliases.append(name.strip())
    seen = {drug.lower()}
    unique: list[str] = []
    for alias in aliases:
        if alias.lower() not in seen:
            seen.add(alias.lower())
            unique.append(alias)
    return unique


# -- commands -------------------------------------------------------------
def command_ingest(args: argparse.Namespace) -> int:
    config = build_config(args)
    directory = Path(args.transcripts) if args.transcripts else None
    indexer = Indexer(config)
    try:
        stats = indexer.ingest(
            directory,
            extract_facts=None if args.facts is None else args.facts,
            force=args.force,
            limit=args.limit,
        )
    finally:
        indexer.close()
    print(json.dumps(stats.as_dict(), indent=2))
    print(
        f"[done] {stats.sources_indexed} indexed, {stats.sources_unchanged} unchanged, "
        f"{stats.chunks_total} chunks, {stats.facts_total} facts"
    )
    return 0


def preflight(config, llm: LocalLLM) -> None:
    """Warn about models that are configured but not installed in Ollama.

    A typo in a model name otherwise surfaces as a confusing failure partway
    through the first section, after retrieval has already run.
    """
    installed = llm.available_models()
    if not installed:
        return
    roles = ["planner", "coverage", "organizer", "writer"]
    if config.get("metadata.enabled", True):
        roles.append("metadata")
    wanted = {role: str(config.get(f"generation.{role}_model")) for role in roles}
    wanted["embedding"] = str(config.get("embedding.model"))
    bare = {name.split(":")[0] for name in installed}
    for role, name in wanted.items():
        if name not in installed and name.split(":")[0] not in bare:
            print(
                f"[warn] {role} model {name!r} is not installed in Ollama "
                f"(have: {', '.join(sorted(installed))})",
                file=sys.stderr,
            )


def command_catalog(args: argparse.Namespace) -> int:
    """Sanitise the CMS export into the clean artifact everything else reads."""
    config = build_config(args)
    source = config.resolve("corpus.catalog_source", "raw_data.txt")
    if not source.is_file():
        print(f"[error] catalog source not found: {source}", file=sys.stderr)
        return 1

    build = catalog_module.build_from_file(source)
    context_dir = None if args.no_context else config.resolve("corpus.catalog_context_dir")
    counts = catalog_module.write_outputs(
        build,
        catalog_dir=config.resolve("corpus.catalog_dir", "catalog"),
        context_dir=context_dir,
    )

    report = build.report()
    print(json.dumps({key: report[key] for key in (
        "compounds", "stacks", "categories", "dropped_commerce_fields",
    )}, indent=2))
    print(f"[scrub] {len(build.scrubbed_notes)} notes cleaned of image-sourcing artifacts")
    print(f"[scrub] {len(build.dropped_paragraphs)} promotional stack paragraphs dropped")
    print(f"[alias] {len(build.alias_collisions)} ambiguous terms claimed by 2+ compounds")
    for warning in build.warnings:
        print(f"[warn] {warning}", file=sys.stderr)
    print(f"[done] wrote {counts['compounds']} compounds, {counts['contexts']} context files")
    return 0


def command_report(args: argparse.Namespace) -> int:
    config = build_config(args)
    slug = args.slug or slugify(args.drug)
    aliases = resolve_aliases(config, args.drug, slug, args.alias or [])

    chunk_index, fact_index = load_indexes(config)
    if chunk_index is None:
        print(
            "[error] no lexical index found. Run `python rag_pipeline.py ingest` first.",
            file=sys.stderr,
        )
        return 1

    llm = LocalLLM.from_config(config)
    preflight(config, llm)
    embedder = Embedder.from_config(config)
    client = open_client(config)
    try:
        chunks = chunk_store(client, config)
        if chunks.count() == 0:
            print("[error] the chunk collection is empty. Run ingest first.", file=sys.stderr)
            return 1
        facts = fact_store(client, config)
        retriever = build_retriever(
            config,
            embedder=embedder,
            chunks=chunks,
            facts=facts,
            chunk_index=chunk_index,
            fact_index=fact_index,
            client=client,
        )
        debug = DebugWriter(
            config.resolve("debug.dir", "debug"),
            enabled=bool(config.get("debug.save_intermediate_results", True)) and not args.no_debug,
        )
        builder = ReportBuilder(
            config, retriever=retriever, llm=llm, embedder=embedder, debug=debug
        )
        if args.sections:
            wanted = {item.strip() for item in args.sections.split(",") if item.strip()}
            available = {section.id for section in config.sections()}
            unknown = wanted - available
            if unknown:
                print(f"[error] unknown section ids: {sorted(unknown)}", file=sys.stderr)
                return 1
            original = config.sections
            config.sections = lambda: [s for s in original() if s.id in wanted]  # type: ignore[method-assign]

        print(f"[report] {args.drug} (aliases: {', '.join(aliases) or 'none'})")
        report = builder.build(args.drug, aliases, slug=slug)
        paths = builder.write_outputs(report)
    finally:
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass

    print(json.dumps(report.stats, indent=2))
    print(f"[done] wrote {paths['report']}")
    print(f"[done] wrote {paths['dossier']}")
    return 0


def command_replay(args: argparse.Namespace) -> int:
    """Re-organize and re-write one section over its saved evidence set.

    Retrieval is deterministic, but the corpus, the planner and the coverage
    loop are not frozen in time. Comparing two organizer or writer prompts
    across two full runs therefore measures those changes plus whatever else
    moved. This replays from ``final_evidence.json``: same forty-five items,
    same order, same provenance, no embedding and no search.
    """
    config = build_config(args)
    slug = args.slug or slugify(args.drug)
    # The same slug the report was written under, so `replay clomiphene-citrate`
    # finds the artifacts `bulk` left for `drafts/rag/clomiphene-citrate.md`.
    # This read `slugify(args.drug)` while honouring `--slug` everywhere else,
    # so a compound whose catalog name carries a parenthetical -- "Clomiphene
    # Citrate (Clomid)" -- could not be replayed by the name its report has.
    directory = config.resolve("debug.dir", "debug") / slug / slugify(args.section)
    source = directory / "final_evidence.json"
    if not source.is_file():
        print(
            f"[error] no saved evidence at {source}. Generate the section once with "
            "`report` and debug artifacts enabled first.",
            file=sys.stderr,
        )
        return 1

    sections = {section.id: section for section in config.sections()}
    section = sections.get(args.section)
    if section is None:
        print(f"[error] unknown section id {args.section!r}: {sorted(sections)}", file=sys.stderr)
        return 1

    payload = json.loads(source.read_text(encoding="utf-8"))
    evidence = [
        Evidence.from_provenance(record) for record in payload.get("evidence") or []
    ]
    if not evidence:
        print(f"[error] {source} holds no evidence", file=sys.stderr)
        return 1

    llm = LocalLLM.from_config(config)
    preflight(config, llm)
    builder = ReportBuilder(
        config,
        retriever=None,
        llm=llm,
        debug=DebugWriter(config.resolve("debug.dir", "debug"), enabled=not args.no_debug),
    )
    print(f"[replay] {args.drug} / {section.id}: {len(evidence)} evidence items, no retrieval")
    outline, written, claims = builder.compose_section(
        drug=args.drug,
        section=section,
        evidence=evidence,
        other_sections=[
            other.heading for other in config.sections() if other.id != section.id
        ],
        already_covered=[item for item in (args.covered or [])],
        already_stated=[item for item in (getattr(args, "stated", None) or [])],
        slug=slug,
    )
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"## {section.heading}\n\n{written.markdown}\n", encoding="utf-8")
        print(f"[done] wrote {path}")

    counts = (claims.get("after") or claims.get("before") or {}).get("by_status") or {}
    print(
        json.dumps(
            {
                "slug": slug,
                "subsections": [item.title for item in outline.subsections],
                "assigned": len(outline.ids_with("assigned")),
                "planned_details": sum(counts.values()),
                "detail_status": counts,
                "rejected_details": len(outline.rejected_details),
                "evidence_reaching_the_writer": len(written.evidence_ids),
                "words": written.word_count,
                # Replay is the tool for iterating on the writer, so it has to
                # say how much of the answer is the writer's own sentences. A
                # transcribing section keeps a healthy word count and a healthy
                # detail tally, and every other number here would call it good.
                "verbatim_ratio": round(written.verbatim_ratio, 3),
                "clipped_spans": written.clipped_spans,
                "transcription_repaired": written.transcription_repaired,
            },
            indent=2,
        )
    )
    if not args.no_debug:
        print(f"[done] artifacts under {directory}")
    return 0


def command_bulk(args: argparse.Namespace) -> int:
    """Generate reports for every catalog compound the corpus can support."""
    config = build_config(args)
    chunk_index, fact_index = load_indexes(config)
    if chunk_index is None:
        print("[error] no index found. Run `python rag_pipeline.py ingest` first.", file=sys.stderr)
        return 1
    if args.min_evidence is not None:
        config.data.setdefault("bulk", {}).setdefault("evidence_floor", {})
        config.data["bulk"]["evidence_floor"]["min_items"] = args.min_evidence

    llm = LocalLLM.from_config(config)
    preflight(config, llm)
    embedder = Embedder.from_config(config)
    client = open_client(config)
    try:
        chunks = chunk_store(client, config)
        if chunks.count() == 0:
            print("[error] the chunk collection is empty. Run ingest first.", file=sys.stderr)
            return 1
        facts = fact_store(client, config)
        retriever = build_retriever(
            config,
            embedder=embedder,
            chunks=chunks,
            facts=facts,
            chunk_index=chunk_index,
            fact_index=fact_index,
            client=client,
        )
        debug = DebugWriter(
            config.resolve("debug.dir", "debug"),
            enabled=bool(config.get("bulk.debug", False)),
        )
        builder = ReportBuilder(
            config, retriever=retriever, llm=llm, embedder=embedder, debug=debug,
            log=lambda message: None,
        )
        runner = BulkRunner(
            config,
            retriever=retriever,
            builder=builder,
            manifest=load_manifest(config.manifest_path),
            ledger_path=config.resolve("bulk.ledger", "drafts/rag/bulk-ledger.jsonl"),
        )
        try:
            stats = runner.run(
                only=args.slug or (),
                category=args.category,
                limit=args.limit,
                fresh=args.fresh,
                force=args.force,
                probe_only=args.probe_only,
            )
        except KeyboardInterrupt:
            print("\n[bulk] interrupted; the ledger is current and a rerun resumes")
            return 130
    finally:
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass

    print(json.dumps(stats.as_dict(), indent=2))
    return 2 if stats.conflicts else 0


def command_search(args: argparse.Namespace) -> int:
    """Run the hybrid retriever directly. Useful for checking recall by hand."""
    config = build_config(args)
    chunk_index, fact_index = load_indexes(config)
    embedder = Embedder.from_config(config)
    client = open_client(config)
    try:
        chunks = chunk_store(client, config)
        facts = fact_store(client, config)
        retriever = build_retriever(
            config,
            embedder=embedder,
            chunks=chunks,
            facts=facts,
            chunk_index=chunk_index,
            fact_index=fact_index,
            client=client,
        )
        run = retriever.retrieve(args.query, aliases=args.alias or [], limit=args.top_k)
        for item in run.evidence:
            payload = item.payload
            print(
                f"{item.label:>4} {item.score:.4f} [{item.kind}] "
                f"{payload.get('locator') or item.source_id} "
                f"({','.join(item.channels)})"
            )
            print(f"      {item.text[:300]}")
        print(
            f"[done] {run.candidates_before_truncation} candidates from "
            f"{len(run.queries)} queries, {len(run.evidence)} returned"
        )
    finally:
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
    return 0


def command_graph(args: argparse.Namespace) -> int:
    """Rebuild the evidence graph from the facts already in the vector store.

    No model calls, ever. The graph is derived from what has been indexed the
    same way the lexical index is, so losing it costs a rebuild of seconds and
    never an extraction. `ingest` keeps it current on its own; this exists for
    the case where it has fallen behind, which `status` reports.
    """
    from dmm.generation.metadata import load_policy
    from dmm.retrieval.evidence_graph import (
        EvidenceGraph,
        facts_from_payloads,
        vocabulary_from_policy,
    )

    config = build_config(args)
    policy_path = config.resolve("metadata.objectives_file", "config/metadata_objectives.yaml")
    if not policy_path.is_file():
        print(f"[graph] no metadata objectives at {policy_path}", file=sys.stderr)
        return 1
    vocabulary = vocabulary_from_policy(load_policy(policy_path))

    client = open_client(config)
    graph = EvidenceGraph(config.evidence_graph_path)
    try:
        facts = fact_store(client, config)
        if not facts.exists():
            print("[graph] no fact collection; nothing to build from")
            return 0
        graph.clear()
        written = {"facts": 0, "domain_links": 0}
        batch: list[dict[str, Any]] = []
        for payload in facts.iter_payloads():
            batch.append(payload)
            if len(batch) >= 2000:
                counts = graph.add(facts_from_payloads(batch), vocabulary)
                written = {key: written[key] + counts[key] for key in written}
                batch = []
                print(f"[graph] {written['facts']} facts", flush=True)
        if batch:
            counts = graph.add(facts_from_payloads(batch), vocabulary)
            written = {key: written[key] + counts[key] for key in written}
        summary = graph.counts()
    finally:
        graph.close()
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
    print(json.dumps({"written": written, "graph": summary}, indent=2))
    return 0


def command_hype(args: argparse.Namespace) -> int:
    """Generate and index hypothetical questions for facts. Opt-in, resumable.

    One model call per fact, so this is a corpus-scale job and it says what it
    will cost before it starts. `--limit` caps the facts a run does work on,
    skipping ones already cached, so repeating the command walks forward through
    the eligible population. Interrupting is safe: the cache is flushed as it
    goes and a rerun resumes.

    The eligible population is `hype.scope`. `domain_relevant` is the default and
    means the facts the evidence graph has linked to at least one risk domain --
    the stage this exists to make cheaper. `all` is every indexed fact, which is
    a much larger job for a much broader benefit.
    """
    from dmm.ingestion.hype import HypeCache, HypeGenerator, HypeStats, questions_from

    config = build_config(args)
    model = str(config.get("hype.model", "qwen3.5:4b"))
    version = int(config.get("hype.prompt_version", 1))
    per_fact = int(config.get("hype.questions_per_fact", 4))
    scope = str(args.scope or config.get("hype.scope", "domain_relevant"))

    llm = LocalLLM.from_config(config)
    available = llm.available_models()
    if available and model not in available:
        print(f"[hype] model {model!r} is not installed in Ollama", file=sys.stderr)
        return 1

    embedder = Embedder.from_config(config)
    client = open_client(config)
    cache = HypeCache(
        config.hype_dir, model=model, prompt_version=version, questions_per_fact=per_fact
    )
    generator = HypeGenerator(
        llm,
        model=model,
        cache=cache,
        questions_per_fact=per_fact,
        num_predict=int(config.get("hype.num_predict", 512)),
    )
    stats = HypeStats()
    graph = None
    try:
        facts = fact_store(client, config)
        questions = hype_store(client, config)
        if not facts.exists():
            print("[hype] no fact collection; extract facts first")
            return 0
        eligible: set[str] | None = None
        if scope == "domain_relevant":
            graph = open_graph(config)
            if graph is None:
                print(
                    "[hype] no evidence graph; run `python rag_pipeline.py graph` first, "
                    "or pass --scope all",
                    file=sys.stderr,
                )
                return 1
            eligible = set(graph.domain_fact_ids())
            print(f"[hype] {len(eligible)} facts carry risk-domain wording")
        if args.naming:
            # Narrow to the facts naming particular compounds. What makes it
            # possible to generate for one compound, measure the channel on it,
            # and only then decide whether the corpus-wide job is worth paying
            # for -- which is the order this feature has to be judged in.
            graph = graph or open_graph(config)
            if graph is None:
                print("[hype] --naming needs an evidence graph", file=sys.stderr)
                return 1
            named = graph._facts_naming(args.naming)
            eligible = named if eligible is None else (eligible & named)
            print(f"[hype] {len(eligible)} of those name {', '.join(args.naming)}")

        pending = []
        for payload in facts.iter_payloads():
            fact_id = str(payload.get("fact_id") or "")
            if not fact_id or (eligible is not None and fact_id not in eligible):
                continue
            pending.append(payload)
        # Cached facts cost nothing, so the estimate is about the rest.
        uncached = [
            payload
            for payload in pending
            if cache.get(str(payload.get("source_id") or ""), str(payload.get("fact_id"))) is None
        ]
        if args.limit is not None:
            uncached = uncached[: args.limit]
        if uncached:
            print(
                f"[hype] {len(uncached)} facts to generate for, about "
                f"{len(uncached) * 1.5 / 3600:.1f}h at one model call each. "
                "Cached facts are skipped and interrupting is safe -- a rerun resumes."
            )

        # Facts whose questions are already in the store. The cache is written
        # before the embedding, so the store can lag it -- a fact that is cached
        # and not indexed is repaired here for no model call, and one that is
        # both is skipped entirely. Without this, every rerun re-embedded and
        # re-upserted the whole eligible population to add one fact.
        indexed: set[str] = set()
        if questions.exists():
            indexed = {
                str(payload.get("parent_fact_id") or "")
                for payload in questions.iter_payloads()
            }

        batch: list[tuple[str, str, dict[str, Any], list[float]]] = []
        wanted = {str(payload.get("fact_id")) for payload in uncached}
        for payload in pending:
            fact_id = str(payload.get("fact_id") or "")
            source_id = str(payload.get("source_id") or "")
            if cache.get(source_id, fact_id) is None and fact_id not in wanted:
                continue
            stats.facts_seen += 1
            if fact_id in indexed and cache.get(source_id, fact_id) is not None:
                stats.facts_cached += 1
                continue
            before = generator.cache_hit_count
            written = generator.questions_for(payload)
            if generator.cache_hit_count > before:
                stats.facts_cached += 1
            else:
                stats.facts_generated += 1
            stats.questions += len(written)
            records = questions_from(payload, written, version)
            if records:
                vectors = embedder.embed_documents([item.question for item in records])
                batch.extend(
                    (item.question_id, item.question, item.payload(), vector)
                    for item, vector in zip(records, vectors)
                )
            if len(batch) >= 256:
                stats.questions_indexed += questions.upsert(batch)
                batch = []
                cache.flush()
                print(
                    f"[hype] {stats.facts_seen} facts, {stats.questions_indexed} questions",
                    flush=True,
                )
        if batch:
            stats.questions_indexed += questions.upsert(batch)
        cache.flush()
        stats.failures = generator.failure_count
    finally:
        cache.flush()
        if graph is not None:
            graph.close()
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
    print(json.dumps(stats.as_dict(), indent=2))
    return 0


def _index_warnings(lexical: dict[str, int], vectors: dict[str, int]) -> list[str]:
    """Say so when the two halves of hybrid retrieval are searching different corpora.

    Every query runs against both a vector index and a lexical one, and their
    scores are fused as though they had seen the same documents. When they have
    not, nothing fails: results are simply drawn from whichever half is complete,
    and the shortfall is invisible. It stayed invisible for a fact index holding
    1,502 of 53,566 facts, which is the reason this check exists.
    """
    warnings: list[str] = []
    for kind in ("chunks", "facts"):
        stored, indexed = vectors[kind], lexical[kind]
        if stored and indexed < stored:
            warnings.append(
                f"the lexical {kind[:-1]} index holds {indexed} of the {stored} {kind} in the "
                f"vector store, so term matching is searching {indexed / stored:.0%} of the "
                "corpus that vector search is. Rebuild it with `python rag_pipeline.py ingest`."
            )
    return warnings


def command_status(args: argparse.Namespace) -> int:
    config = build_config(args)
    manifest = load_manifest(config.manifest_path)
    chunk_index, fact_index = load_indexes(config)
    client = open_client(config)
    try:
        chunk_count = chunk_store(client, config).count()
        fact_count = fact_store(client, config).count()
        questions = hype_store(client, config)
        hype_count = questions.count() if questions.exists() else 0
    finally:
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
    lexical = {
        "chunks": len(chunk_index) if chunk_index else 0,
        "facts": len(fact_index) if fact_index else 0,
    }
    warnings = _index_warnings(lexical, {"chunks": chunk_count, "facts": fact_count})
    graph = open_graph(config)
    graph_counts = {}
    if graph is not None:
        try:
            graph_counts = graph.counts()
        finally:
            graph.close()
    # The same failure the lexical check exists for, in a third index. A graph
    # built before the last extraction offers candidates out of a corpus that has
    # moved on, and offering fewer candidates than it should is invisible.
    if fact_count and graph_counts and graph_counts["facts"] < fact_count:
        warnings.append(
            f"the evidence graph holds {graph_counts['facts']} of the {fact_count} facts in the "
            "vector store, so risk-domain candidates come from a smaller corpus than retrieval "
            "does. Rebuild it with `python rag_pipeline.py graph`."
        )
    print(
        json.dumps(
            {
                "config": str(config.path) if config.path else "(defaults)",
                "manifest": {
                    "generated_at": manifest.get("generated_at"),
                    "sources": len(manifest.get("sources", {})),
                    "settings": manifest.get("settings"),
                    "fact_settings": manifest.get("fact_settings"),
                },
                "qdrant": {
                    "chunks": chunk_count,
                    "facts": fact_count,
                    "hype_questions": hype_count,
                },
                "bm25": lexical,
                "evidence_graph": graph_counts or None,
                "warnings": warnings,
                "sections": [section.id for section in config.sections()],
            },
            indent=2,
        )
    )
    for warning in warnings:
        print(f"[warn] {warning}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Every subcommand, wired but not run.

    Split out of ``main`` so a flag can be asserted on without dispatching to a
    handler that would want a model and the vector store.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="path to pipeline.yaml (default: config/pipeline.yaml)")
    parser.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set retrieval.dense_top_k=20",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="chunk, embed, and index every configured source")
    ingest.add_argument("transcripts", nargs="?", help="transcript directory (default: from config)")
    ingest.add_argument("--force", action="store_true", help="reindex every source document")
    ingest.add_argument("--limit", type=int, help="process only the first N source documents")
    ingest.add_argument(
        "--facts", dest="facts", action="store_true", default=None, help="extract atomic facts"
    )
    ingest.add_argument(
        "--no-facts", dest="facts", action="store_false", help="skip atomic fact extraction"
    )
    ingest.set_defaults(handler=command_ingest)

    cat = sub.add_parser("catalog", help="build the clean compound catalog from raw_data.txt")
    cat.add_argument(
        "--no-context",
        action="store_true",
        help="skip regenerating drafts/catalog-context/<slug>.json",
    )
    cat.set_defaults(handler=command_catalog)

    report = sub.add_parser("report", help="generate a report section by section")
    report.add_argument("drug")
    report.add_argument("--alias", action="append", default=[], help="repeatable alias")
    report.add_argument("--slug", help="output slug (default: slugified drug name)")
    report.add_argument("--sections", help="comma-separated section ids to generate")
    report.add_argument("--no-debug", action="store_true", help="do not write debug artifacts")
    report.set_defaults(handler=command_report)

    replay = sub.add_parser(
        "replay",
        help="re-organize and re-write one section over its saved final_evidence.json",
        description=(
            "Runs the organizer, the writer and the planned-detail check over the evidence "
            "set a previous run selected, with no retrieval and no embedding. This is how a "
            "change to organizing or writing is measured without retrieval variation being "
            "attributed to it."
        ),
    )
    replay.add_argument("drug")
    replay.add_argument("section", help="section id, as in config/report_sections.yaml")
    replay.add_argument("--slug", help="output slug (default: slugified drug name)")
    replay.add_argument(
        "--covered",
        action="append",
        default=[],
        help="repeatable: a subsection an earlier section already wrote",
    )
    replay.add_argument(
        "--stated",
        action="append",
        default=[],
        help="repeatable: a fact an earlier section already promoted",
    )
    replay.add_argument("--out", help="also write the section markdown to this path")
    replay.add_argument("--no-debug", action="store_true", help="do not write debug artifacts")
    replay.set_defaults(handler=command_replay)

    bulk = sub.add_parser("bulk", help="generate reports for every catalog compound")
    bulk.add_argument("--slug", action="append", default=[], help="restrict to these slugs")
    bulk.add_argument("--category", help="restrict to one catalog category")
    bulk.add_argument("--limit", type=int, help="stop after N generated reports")
    bulk.add_argument(
        "--fresh",
        action="store_true",
        help="regenerate current reports whose files still match the ledger",
    )
    bulk.add_argument(
        "--force",
        action="store_true",
        help="regenerate everything, overwriting reports that were hand-edited or "
             "written outside a bulk run; the only way to clear a conflict",
    )
    bulk.add_argument(
        "--min-evidence", type=int, help="override bulk.evidence_floor.min_items"
    )
    bulk.add_argument(
        "--probe-only",
        action="store_true",
        help="triage every compound and write the coverage report without generating",
    )
    bulk.set_defaults(handler=command_bulk)

    search = sub.add_parser("search", help="run hybrid retrieval directly")
    search.add_argument("query", nargs="+")
    search.add_argument("--alias", action="append", default=[])
    search.add_argument("--top-k", type=int, default=20)
    search.set_defaults(handler=command_search)

    hype = sub.add_parser(
        "hype",
        help="generate and index hypothetical questions for facts (opt-in, resumable)",
    )
    hype.add_argument("--limit", type=int, help="cap the facts this run generates for")
    hype.add_argument(
        "--naming",
        action="append",
        default=[],
        help="restrict to facts naming this compound (repeatable)",
    )
    hype.add_argument(
        "--scope",
        choices=["domain_relevant", "all"],
        help="which facts are eligible (default: hype.scope)",
    )
    hype.set_defaults(handler=command_hype)

    graph = sub.add_parser(
        "graph",
        help="rebuild the evidence graph from indexed facts (no model calls)",
    )
    graph.set_defaults(handler=command_graph)

    status = sub.add_parser("status", help="show corpus and index state")
    status.set_defaults(handler=command_status)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
