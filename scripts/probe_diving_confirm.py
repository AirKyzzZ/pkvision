#!/usr/bin/env python3
"""Fresh MTL-AQA dives, to confirm what was tuned on the 200 development dives.

    python scripts/probe_diving_confirm.py sample            # the frozen fresh list, no download
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import probe_diving_counter as pilot  # noqa: E402

DEVELOPMENT = ROOT / "docs/science-superpowers/probes/2026-11-26-diving-counter-dev-dives.json"
QUOTA = {4: 35, 5: 45, 6: 35, 7: 45, 9: 40}


def order(key: tuple[int, int]) -> str:
    return hashlib.sha1(f"mtl-confirm:{key[0]}:{key[1]}".encode()).hexdigest()


def development() -> set[tuple[int, int]]:
    return {tuple(k) for k in json.loads(DEVELOPMENT.read_text())}


def fresh(ann: dict, used: set, unavailable: set = frozenset()) -> list[tuple[int, int]]:
    pool = sorted((k for k in ann if k[0] in pilot.VIDEOS_720P and k not in used and k not in unavailable), key=order)
    return [k for half_turns, quota in QUOTA.items() for k in [d for d in pool if ann[d]["ss_no"] == half_turns][:quota]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("sample",))
    parser.parse_args()
    ann = pilot.annotations()
    chosen = fresh(ann, development(), pilot.unavailable())
    print(json.dumps({"dives": len(chosen), "by_somersault": dict(sorted(Counter(ann[k]["ss_no"] / 2 for k in chosen).items())),
                      "by_twist": dict(sorted(Counter(ann[k]["tw_no"] / 2 for k in chosen).items())),
                      "by_video": dict(sorted(Counter(k[0] for k in chosen).items())),
                      "frames": sum(ann[k]["end_frame"] - ann[k]["start_frame"] + 1 for k in chosen)}, indent=1))


if __name__ == "__main__":
    main()
