"""Did switching the dense backend change any retrieval window?

`work/risk_domain_window.py` prints counts. A window that kept the same number
of items in a different order prints identically, which is exactly the change
worth catching: rank feeds RRF fusion, so a reordering moves fused scores even
when membership is untouched.

So this reads the two `--json` records and compares the ordered `keys` arrays
per domain, position by position. Three outcomes, and they mean different
things:

  identical            the backends agree completely; the batched path is a
                       drop-in and the corpus can be regenerated on it
  same set, reordered  membership is intact and only order moved. Benign *if*
                       the moves are ties, which `work/batched_dense_spike.py`
                       measured on the live corpus -- every reordering there had
                       a score gap of exactly 0.000e+00
  membership differs   a document entered or left a window. Not a tie, and the
                       backends are not interchangeable until it is explained

Usage:

    python work/window_backend_diff.py work/window-replica-qdrant.json \\
        work/window-replica-matrix.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def windows(record: dict) -> dict[str, list[str]]:
    """domain -> ordered keys, from whichever section the harness wrote."""
    for section in ("narrowed", "narrowed_without_graph", "baseline"):
        block = record.get(section)
        if isinstance(block, dict) and block:
            return {
                domain: list((entry or {}).get("keys") or [])
                for domain, entry in block.items()
                if isinstance(entry, dict)
            }
    return {}


def scored(record: dict) -> dict:
    """domain -> {key: fused score}, when the harness recorded them.

    Scores are what separate a tie from a behaviour change; keys alone cannot.
    Older records have no `scores` field and fall back to saying so rather than
    guessing.
    """
    for section in ("narrowed", "narrowed_without_graph", "baseline"):
        block = record.get(section)
        if isinstance(block, dict) and block:
            out = {}
            for domain, entry in block.items():
                if not isinstance(entry, dict):
                    continue
                keys = entry.get("keys") or []
                raw = entry.get("scores") or []
                if raw and len(raw) == len(keys):
                    out[domain] = {k: float(v) for k, v in zip(keys, raw)}
            return out
    return {}


def classify(a, b, sa, sb):
    """Do the two windows differ anywhere their fused scores differ?

    A difference confined to positions carrying equal scores is one arbitrary
    order resolved two ways. A difference where the scores differ is the backend
    ranking things differently, which is a behaviour change.
    """
    if not sa or not sb:
        return "unscored", []
    offenders = []
    only_a, only_b = set(a) - set(b), set(b) - set(a)
    for key in sorted(only_a):
        here = sa.get(key)
        if here is None or not any(sb.get(t) == here for t in only_b):
            offenders.append(("membership", key, here))
    for key in sorted(only_b):
        here = sb.get(key)
        if here is None or not any(sa.get(t) == here for t in only_a):
            offenders.append(("membership", key, here))
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        xs, ys = sa.get(x), sb.get(y)
        if xs is None or ys is None or xs != ys:
            offenders.append(("order", f"pos {i}: {x} vs {y}", (xs, ys)))
    return ("tie" if not offenders else "behaviour"), offenders


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    left_path, right_path = Path(sys.argv[1]), Path(sys.argv[2])
    left = windows(json.loads(left_path.read_text(encoding="utf-8")))
    right = windows(json.loads(right_path.read_text(encoding="utf-8")))

    domains = sorted(set(left) | set(right))
    if not domains:
        print("[error] no windows found in either record", file=sys.stderr)
        return 1

    left_scores = scored(json.loads(left_path.read_text(encoding="utf-8")))
    right_scores = scored(json.loads(right_path.read_text(encoding="utf-8")))

    identical = ties = behaviour = 0
    all_offenders = []
    print(f"{'domain':<22} {'items':>6}  {'shape':<26} scores say")
    for domain in domains:
        a, b = left.get(domain, []), right.get(domain, [])
        if a == b:
            identical += 1
            print(f"{domain:<22} {len(a):>6}  {'identical':<26} -")
            continue
        if set(a) == set(b):
            moved = sum(1 for x, y in zip(a, b) if x != y)
            shape = f"reordered ({moved} of {len(a)})"
        else:
            shape = f"membership (+{len(set(b) - set(a))} / -{len(set(a) - set(b))})"
        kind, offenders = classify(a, b, left_scores.get(domain), right_scores.get(domain))
        if kind == "tie":
            ties += 1
            note = "TIE (equal scores)"
        elif kind == "unscored":
            behaviour += 1
            note = "no scores recorded -- rerun the harness"
        else:
            behaviour += 1
            note = f"DIFFERENT SCORES ({len(offenders)})"
            all_offenders.append((domain, offenders))
        print(f"{domain:<22} {len(a):>6}  {shape:<26} {note}")

    for domain, offenders in all_offenders:
        print(f"\n  {domain}:")
        for what, where, sc in offenders[:4]:
            print(f"    {what:<11} {where}  scores={sc}")

    total = len(domains)
    print(
        f"\n{identical}/{total} identical, {ties} differing only where scores are "
        f"equal, {behaviour} differing where scores differ"
    )
    if behaviour:
        print(
            "\nThe backends rank differently somewhere the scores are not equal. "
            "That is a behaviour change, not an arbitrary order resolved two ways."
        )
    else:
        print(
            "\nEvery difference sits where both windows carry the same fused "
            "score: the same window with an arbitrary order resolved differently."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
