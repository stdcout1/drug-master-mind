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

    identical = reordered = changed = 0
    print(f"{'domain':<22} {'items':>6}  result")
    for domain in domains:
        a, b = left.get(domain, []), right.get(domain, [])
        if a == b:
            identical += 1
            verdict = "identical"
        elif set(a) == set(b):
            reordered += 1
            moved = sum(1 for x, y in zip(a, b) if x != y)
            verdict = f"REORDERED ({moved} of {len(a)} positions)"
        else:
            changed += 1
            gained, lost = set(b) - set(a), set(a) - set(b)
            verdict = f"MEMBERSHIP CHANGED (+{len(gained)} / -{len(lost)})"
        print(f"{domain:<22} {len(a):>6}  {verdict}")

    total = len(domains)
    print(
        f"\n{identical}/{total} windows identical, {reordered} reordered, "
        f"{changed} with different membership"
    )
    if changed:
        print(
            "\nMembership moved. That is not a tie, and the backends are not "
            "interchangeable until it is explained."
        )
    elif reordered:
        print(
            "\nMembership is intact and only order moved. Benign if those are "
            "ties -- confirm against the score gaps before adopting."
        )
    else:
        print("\nThe batched backend reproduces the shipped windows exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
