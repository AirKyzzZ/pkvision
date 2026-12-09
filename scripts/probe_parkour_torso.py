#!/usr/bin/env python3
"""Does the diving recipe carry to parkour? Owner-clicked shoulders and hips on parkour frames. (exploratory)

Question: docs/science-superpowers/questions/2026-12-09-parkour-torso-annotation.md

    python scripts/probe_parkour_torso.py sample      frames to label and their neighbours, for data/labeling/torso_2026-12/label.html
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import probe_rule_counter as november  # noqa: E402

BLIND = ROOT / "data/labeling/retest_2026-11/queue.json"
PAGE = ROOT / "data/labeling/torso_2026-12"
POOL_SOURCE = "unified"
SEED, QUEUE, TEST = 0, 350, 50
MIDDLE = (0.2, 0.8)
NEIGHBOURS = (-4, -2, 2, 4)
JPEG_QUALITY = 95


def pool(rows: list[dict], excluded: set[str], available: set[str]) -> list[str]:
    return sorted(row["slug"] for row in rows if row["source"] == POOL_SOURCE and row["slug"] not in excluded and row["slug"] in available)


def drawn(slugs: list[str], seed: int) -> list[str]:
    return [slugs[i] for i in np.random.default_rng(seed).permutation(len(slugs))]


def middle_frame(rng: np.random.Generator, frames: int) -> int:
    low = int(frames * MIDDLE[0])
    return int(rng.integers(low, max(int(frames * MIDDLE[1]), low + 1)))


def wanted_frames(target: int, frames: int) -> dict[str, int]:
    return {"": target, **{f"_{'m' if step < 0 else 'p'}{abs(step)}": min(max(target + step, 0), frames - 1) for step in NEIGHBOURS}}


def read_frames(path: Path, indices: set[int]) -> dict[int, np.ndarray]:
    import cv2

    cap, found, index = cv2.VideoCapture(str(path)), {}, 0
    while index <= max(indices):
        ok, frame = cap.read()
        if not ok:
            break
        if index in indices:
            found[index] = frame
        index += 1
    cap.release()
    return found


def frame_count(path: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def cmd_sample() -> None:
    import cv2

    rows = json.loads(november.MANIFEST.read_text(encoding="utf-8"))["clips"]
    gold = {json.loads(line)["slug"] for line in november.VOTES.read_text(encoding="utf-8").splitlines()}
    blind = {row["slug"] for row in json.loads(BLIND.read_text(encoding="utf-8"))}
    available = {path.stem for path in november.CLIPS.glob("*.mp4")}
    slugs = pool(rows, gold | blind, available)
    if set(slugs) & set(november.reference_set()):
        sys.exit("a gold clip is in the pool")
    rng, items = np.random.default_rng(SEED), []
    (PAGE / "frames").mkdir(parents=True, exist_ok=True)
    for slug in drawn(slugs, SEED):
        if len(items) == QUEUE:
            break
        path = november.CLIPS / f"{slug}.mp4"
        frames = frame_count(path)
        if frames < 10:
            continue
        target = middle_frame(rng, frames)
        wanted = wanted_frames(target, frames)
        found = read_frames(path, set(wanted.values()))
        if set(wanted.values()) - set(found):
            continue
        for suffix, index in wanted.items():
            cv2.imwrite(str(PAGE / "frames" / f"{len(items):03d}{suffix}.jpg"), found[index], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        height, width = found[target].shape[:2]
        items.append({"i": len(items), "slug": slug, "frame": target, "frames": frames, "width": width, "height": height,
                      "role": "test" if len(items) < TEST else "train"})
    (PAGE / "items.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    shown = [{"i": item["i"], "w": item["width"], "h": item["height"]} for item in items]
    (PAGE / "items.js").write_text(f"const ITEMS = {json.dumps(shown)};\nconst TEST_FRAMES = {TEST};\n", encoding="utf-8")
    print(f"pool {len(slugs)} clips, {len(gold)} gold and {len(blind)} blind left out, {len(items)} frames written")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("sample",))
    {"sample": cmd_sample}[parser.parse_args().cmd]()


if __name__ == "__main__":
    main()
