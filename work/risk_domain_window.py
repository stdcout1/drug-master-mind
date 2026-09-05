#!/usr/bin/env python3
"""Measure what a narrower risk-domain window costs, without spending a GPU hour.

The risk-domain passes were the most expensive prefill in a report: sixteen
prompts, each rendering 45 evidence items and 12 KB of hydration, to produce a
handful of concerns. Narrowing that window is only safe if the passages the
domains were actually grounded on stay inside it -- and that is checkable
without calling a model at all, because retrieval is deterministic and the
previous run wrote down what it cited.

    baseline debug artifacts        this run
    ------------------------        --------------------------------
    metadata_grounded.json   ->     which evidence ids each domain cited
    final_evidence.json      ->     what those ids point at (kind:doc_id)
                                    re-retrieve under the new settings
                                    is every cited passage still in the window?

Retention below 100% is the failure this exists to catch: it means a domain that
was grounded on a passage would no longer be shown it. The fix for a shortfall is
a wider window or a graph link, never shipping the loss.

    python work/risk_domain_window.py trenbolone
    python work/risk_domain_window.py trenbolone --alias "Trenbolone Acetate"
    python work/risk_domain_window.py trenbolone --json out.json

Runs both configurations in one process, so the two numbers come from the same
corpus and the same embedding cache.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmm.config import load_config
from dmm.debug import slugify
from dmm.generation.metadata import load_policy
from dmm.generation.metadata_extractor import (
    domain_of,
    evidence_for,
    expand_queries,
    merge_objective_runs,
    risk_objectives,
)
from dmm.generation.prompts import format_evidence
from dmm.retrieval.evidence_graph import open_graph
from dmm.retrieval.hybrid_retriever import HybridRetriever
from dmm.retrieval.store import chunk_store, fact_store, hype_store, open_client
from dmm.ingestion.indexer import load_indexes
from dmm.models.embeddings import Embedder


def cited_by_domain(debug_dir: Path, drug: str) -> dict[str, set[str]]:
    """Which passages each risk domain was actually grounded on, last run.

    Evidence labels are per-run, so they are resolved through that run's own
    ``final_evidence.json`` into ``kind:doc_id`` keys, which survive relabelling.
    """
    directory = debug_dir / slugify(drug) / "metadata"
    grounded = directory / "metadata_grounded.json"
    final = directory / "final_evidence.json"
    if not grounded.is_file() or not final.is_file():
        return {}
    labels: dict[str, str] = {}
    for record in json.loads(final.read_text(encoding="utf-8")).get("evidence") or []:
        label = record.get("evidence_id")
        doc_id = record.get("doc_id")
        if label and doc_id:
            labels[str(label)] = f"{record.get('kind', 'chunk')}:{doc_id}"
    cited: dict[str, set[str]] = {}
    fields = json.loads(grounded.read_text(encoding="utf-8"))
    for entry in fields.get("risk_domains") or []:
        domain = str(entry.get("domain") or "")
        if not domain:
            continue
        keys = cited.setdefault(domain, set())

        def collect(record: dict[str, Any]) -> None:
            # The debug artifact writes `evidence_ids` and the frontmatter
            # renders `evidence_refs`. Both name the same labels; read either.
            for field in ("evidence_ids", "evidence_refs"):
                for reference in record.get(field) or []:
                    key = labels.get(str(reference))
                    if key:
                        keys.add(key)

        collect(entry)
        for concern in entry.get("concerns") or []:
            if isinstance(concern, dict):
                collect(concern)
    return cited


def domain_windows(
    config,
    retriever: HybridRetriever,
    *,
    drug: str,
    aliases: Sequence[str],
    pass_limit: int,
    use_graph: bool,
    hydration: tuple[int, int],
) -> dict[str, dict[str, Any]]:
    """Re-run metadata retrieval and report each domain's window.

    Mirrors ``MetadataExtractor.retrieve`` -- same objectives, same expansion,
    same union -- so what this measures is what a real run would show a domain
    pass, not an approximation of it.
    """
    policy = load_policy(config.resolve("metadata.objectives_file"))
    query_limit = int(config.get("metadata.max_queries_per_objective", 40))
    retrieval_limit = int(config.get("metadata.retrieval_limit", 60))
    evidence_limit = int(config.get("metadata.evidence_limit", 900))
    excerpt = int(config.get("generation.evidence_excerpt_chars", 900))

    alias_list = [drug, *[alias for alias in aliases if alias.lower() != drug.lower()]]
    objectives = [*policy.objectives, *risk_objectives(policy)]
    passes = []
    for objective in objectives:
        queries = expand_queries(objective, drug, alias_list, query_limit)
        if not queries:
            continue
        domain = domain_of(objective.id) if use_graph else ""
        run = retriever.retrieve(
            queries, aliases=alias_list, limit=retrieval_limit, graph_domain=domain
        )
        passes.append((objective, run))

    evidence = merge_objective_runs([(objective.id, run) for objective, run in passes], evidence_limit)
    windows: dict[str, dict[str, Any]] = {}
    for objective, run in passes:
        domain = domain_of(objective.id)
        if not domain:
            continue
        window = evidence_for(run, evidence, pass_limit)
        block = format_evidence(
            window,
            excerpt_chars=excerpt,
            context_chars=hydration[0],
            context_budget=hydration[1],
        )
        channels: dict[str, int] = {}
        for item in window:
            for channel in item.channels:
                channels[channel] = channels.get(channel, 0) + 1
        windows[domain] = {
            "items": len(window),
            "prompt_chars": len(block),
            "keys": [item.key for item in window],
            # The fused score beside each key, because `keys` alone cannot tell a
            # tie from a behaviour change. Two windows that differ only where the
            # scores are equal are the same window with an arbitrary order
            # resolved differently; two that differ where the scores differ are
            # not. Full precision on purpose -- the question is exact equality,
            # and rounding here would manufacture ties that do not exist.
            "scores": [repr(float(item.score)) for item in window],
            "channels": channels,
            "only_graph": sorted(
                item.key for item in window if item.channels == ["graph"]
            ),
            # Same question asked of the other optional channel: an item no
            # ranking channel found, which is the only way a channel adds reach
            # rather than reweighting what was already in the window.
            "only_hype": sorted(
                item.key for item in window if item.channels == ["hype"]
            ),
        }
    return windows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("drug")
    parser.add_argument("--alias", action="append", default=[])
    parser.add_argument("--config", default="config/pipeline.yaml")
    parser.add_argument("--baseline-limit", type=int, default=45)
    parser.add_argument("--baseline-budget", type=int, default=12000)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="override metadata.risk_domains.pass_evidence_limit for this measurement",
    )
    parser.add_argument(
        "--graph-candidates",
        type=int,
        default=None,
        help="override retrieval.graph_top_k (0 turns the graph channel off)",
    )
    parser.add_argument(
        "--hype-top-k",
        type=int,
        default=None,
        help="override retrieval.hype_top_k (0 turns the channel off)",
    )
    parser.add_argument("--json", dest="json_path", help="write the full record here")
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    if args.hype_top_k is not None:
        config.data.setdefault("retrieval", {})["hype_top_k"] = args.hype_top_k
    if args.graph_candidates is not None:
        config.data.setdefault("retrieval", {})["graph_top_k"] = args.graph_candidates
        config.data.setdefault("metadata", {}).setdefault("risk_domains", {}).setdefault(
            "graph", {}
        )["enabled"] = bool(args.graph_candidates)
    narrow_limit = args.limit or int(
        config.get("metadata.risk_domains.pass_evidence_limit", 24)
    )
    debug_dir = config.resolve("debug.dir", "debug")
    cited = cited_by_domain(debug_dir, args.drug)

    embedder = Embedder.from_config(config)
    chunk_index, fact_index = load_indexes(config)
    client = open_client(config)
    graph = open_graph(config)
    try:
        facts = fact_store(client, config)
        questions = hype_store(client, config)
        retriever = HybridRetriever(
            embedder=embedder,
            chunk_store=chunk_store(client, config),
            fact_store=facts if facts.exists() else None,
            chunk_index=chunk_index,
            fact_index=fact_index,
            # Follows `hype.enabled` unless --hype-top-k asked for it, so the
            # harness measures what a real run would do by default and can still
            # be pointed at the channel deliberately.
            hype_store=(
                questions
                if questions.exists()
                and (bool(config.get("hype.enabled", False)) or bool(args.hype_top_k))
                else None
            ),
            graph=graph,
            config=config,
        )
        baseline = domain_windows(
            config,
            retriever,
            drug=args.drug,
            aliases=args.alias,
            pass_limit=args.baseline_limit,
            use_graph=False,
            hydration=(
                int(config.get("metadata.hydration.context_chars", 250)),
                args.baseline_budget,
            ),
        )
        # The same narrow window with the graph channel off, so the graph's
        # contribution is a difference between two windows rather than a
        # property claimed of one.
        narrowed_no_graph = domain_windows(
            config,
            retriever,
            drug=args.drug,
            aliases=args.alias,
            pass_limit=narrow_limit,
            use_graph=False,
            hydration=(
                int(config.get("metadata.risk_domains.hydration.context_chars", 250)),
                int(config.get("metadata.risk_domains.hydration.context_budget", 6000)),
            ),
        )
        narrowed = domain_windows(
            config,
            retriever,
            drug=args.drug,
            aliases=args.alias,
            pass_limit=narrow_limit,
            use_graph=True,
            hydration=(
                int(config.get("metadata.risk_domains.hydration.context_chars", 250)),
                int(config.get("metadata.risk_domains.hydration.context_budget", 6000)),
            ),
        )
    finally:
        if graph is not None:
            graph.close()
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass

    rows = []
    for domain in sorted(narrowed):
        before, after = baseline.get(domain, {}), narrowed[domain]
        wanted = cited.get(domain, set())
        after_keys = set(after["keys"])
        kept = {key for key in wanted if key in after_keys}
        without = set(narrowed_no_graph.get(domain, {}).get("keys", []))
        added = after_keys - without
        rows.append(
            {
                "domain": domain,
                "baseline_chars": before.get("prompt_chars", 0),
                "chars": after["prompt_chars"],
                "items": after["items"],
                "cited": len(wanted),
                # The control. If the *baseline* window re-run today does not
                # hold the passages the baseline run cited, the corpus has moved
                # since then and no comparison against it means anything -- the
                # narrowing is not what lost them.
                "retained_in_baseline": len(wanted & set(before.get("keys", []))),
                "retained": len(kept),
                "retained_without_graph": len(wanted & without),
                "lost": sorted(wanted - kept),
                # The cited set itself. `lost` records the complement, so
                # without this a later diff cannot recover which passages were
                # retained without re-deriving the baseline artifacts.
                "cited_keys": sorted(wanted),
                "graph_added": len(added),
                "graph_rescued": sorted(key for key in added if key in wanted),
                "channels": after["channels"],
            }
        )

    total_before = sum(row["baseline_chars"] for row in rows)
    total_after = sum(row["chars"] for row in rows)
    cited_total = sum(row["cited"] for row in rows)
    kept_total = sum(row["retained"] for row in rows)
    print(
        f"{'domain':<20} {'before':>9} {'after':>9} {'cited':>6} {'base':>5} "
        f"{'kept':>5} {'no graph':>9} {'graph new':>10}"
    )
    for row in rows:
        print(
            f"{row['domain']:<20} {row['baseline_chars']:>9} {row['chars']:>9} "
            f"{row['cited']:>6} {row['retained_in_baseline']:>5} {row['retained']:>5} "
            f"{row['retained_without_graph']:>9} {row['graph_added']:>10}"
        )
    saved = (1 - total_after / total_before) if total_before else 0.0
    print(
        f"\ntotal prompt characters {total_before} -> {total_after} ({saved:.0%} smaller)\n"
        f"baseline-cited passages still in the 45-item baseline window "
        f"{sum(row['retained_in_baseline'] for row in rows)}/{cited_total}\n"
        f"baseline-cited passages retained {kept_total}/{cited_total}"
        + ("" if cited_total else "  (no baseline run on disk to compare against)")
        + f"\nretained without the graph channel "
        f"{sum(row['retained_without_graph'] for row in rows)}/{cited_total}, "
        f"rescued by it {sum(len(row['graph_rescued']) for row in rows)}"
    )
    for row in rows:
        if row["lost"]:
            print(f"[lost] {row['domain']}: {', '.join(row['lost'])}", file=sys.stderr)

    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps(
                {"drug": args.drug, "rows": rows, "baseline": baseline, "narrowed": narrowed},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
