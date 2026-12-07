#!/usr/bin/env python3
"""The candidate skeletons on the 47 gold parkour clips of the November probe. Exploratory, no decision weight.

    python scripts/probe_skeleton_parkour.py detect            # athlete boxes and arm C, GPU
    python scripts/probe_skeleton_parkour.py pose --arm H      # one arm on the stored boxes, GPU
    python scripts/probe_skeleton_parkour.py score
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pose.gap_aware import count_flips  # noqa: E402
from core.pose.rule_counters import count  # noqa: E402
from scripts import probe_rule_counter as november  # noqa: E402
from scripts import probe_skeleton_bakeoff as bakeoff  # noqa: E402

OUT = ROOT / "data/keypoints/bakeoff_parkour"
RESULTS = ROOT / "docs/science-superpowers/probes/2026-12-07-skeleton-bakeoff-parkour.json"
DETECTED, STORED_ARMS = "C", ("H", "M", "W", "V")
OWN_FLIPS = {"backflip": 1.0, "frontflip": 1.0, "gainer": 1.0, "back_double_full": 1.0, "double_cork": 1.0}


def clip_frames(path: Path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def pose_frames(model, frames, boxes: np.ndarray) -> dict[str, np.ndarray]:
    from scripts.probe_rule_counter import _joints, _pose_rotated

    variants = {variant: [] for variant in bakeoff.VARIANTS}
    for frame, box in zip(frames, boxes, strict=True):
        if not box.any():
            for variant in bakeoff.VARIANTS:
                variants[variant].append(np.zeros((17, 3), np.float32))
            continue
        box = box.tolist()
        plain = _joints(*model(frame, bboxes=[box]))
        rotations = [plain] + [_pose_rotated(model, frame, box, angle) for angle in (90, 180, 270)]
        variants["plain"].append(plain)
        variants["rot4"].append(max(rotations, key=lambda joints: float(joints[:, 2].mean())))
    return {variant: np.stack(kept) if kept else np.zeros((0, 17, 3), np.float32) for variant, kept in variants.items()}


def save(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with open(part, "wb") as handle:
        np.savez(handle, **arrays)
    part.replace(path)


def cmd_detect() -> None:
    import cv2
    from rtmlib import Body

    from scripts.extract_pose import resolve_device

    body = Body(mode="performance", backend="onnxruntime", device=resolve_device("cuda"))
    if "CUDAExecutionProvider" not in body.pose_model.session.get_providers():
        sys.exit("the pose model is not on the GPU")
    for name, path in november.targets():
        out = OUT / "boxes" / f"{name}.npz"
        if out.is_file():
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        boxes = []
        for frame in clip_frames(path):
            found = body.det_model(frame)
            people = [list(map(float, b[:4])) for b in found] if found is not None else []
            boxes.append(max(people, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if people else [0.0] * 4)
        boxes = np.array(boxes, np.float32).reshape(-1, 4)
        save(OUT / DETECTED / f"{name}.npz", pose_frames(body.pose_model, clip_frames(path), boxes))
        save(out, {"boxes": boxes, "fps": np.array(fps)})
        print(out.name, len(boxes), flush=True)


def cmd_pose(arm: str) -> None:
    from scripts.pose_candidates import build

    model = build(arm)
    for name, path in november.targets():
        out = OUT / arm / f"{name}.npz"
        if out.is_file():
            continue
        save(out, pose_frames(model, clip_frames(path), np.load(OUT / "boxes" / f"{name}.npz")["boxes"]))
        print(out.name, flush=True)


def share(hits: int, n: int) -> str:
    return f"{hits}/{n}"


def tally(truth: dict[str, dict], readings: dict[str, dict]) -> dict:
    def exact(field: str, cue: str, slugs) -> int:
        return sum(readings[s][field] is not None and abs(readings[s][field] - truth[s][cue]) < 0.01 for s in slugs)

    slugs = sorted(truth)
    return {
        "flip_gap_aware": share(exact("gap_aware", "flip", slugs), len(slugs)),
        "flip_frozen": share(exact("frozen_flip", "flip", slugs), len(slugs)),
        "twist_frozen": share(exact("frozen_twist", "twist", slugs), len(slugs)),
        "flip_gap_aware_by_truth": {str(v): share(exact("gap_aware", "flip", [s for s in slugs if truth[s]["flip"] == v]),
                                               sum(truth[s]["flip"] == v for s in slugs))
                                    for v in sorted({truth[s]["flip"] for s in slugs})},
    }


def cmd_score() -> None:
    truth = november.reference_set()
    names = [name for name, _ in november.targets()]
    fps = {name: float(np.load(OUT / "boxes" / f"{name}.npz")["fps"]) for name in names}
    reference_scale = bakeoff.torso_confidence_p95([np.load(OUT / DETECTED / f"{name}.npz")["rot4"] for name in names])
    report = {"n": len(truth), "status": "exploratory, clips already used in November, no decision weight",
              "constant_flip": share(Counter(v["flip"] for v in truth.values()).most_common(1)[0][1], len(truth)),
              "constant_twist": share(Counter(v["twist"] for v in truth.values()).most_common(1)[0][1], len(truth)),
              "confidence_factors": {}, "arms": {}, "own_clips": {}}
    for arm in (DETECTED, *STORED_ARMS):
        if not all((OUT / arm / f"{name}.npz").is_file() for name in names):
            continue
        for variant in bakeoff.VARIANTS:
            label = f"{arm}_{variant}"
            clips = [np.load(OUT / arm / f"{name}.npz")[variant] for name in names]
            if arm in bakeoff.OFF_SCALE_ARMS:
                report["confidence_factors"][label] = round(reference_scale / bakeoff.torso_confidence_p95(clips), 4)
                clips = bakeoff.rescaled(clips, report["confidence_factors"][label])
            readings = {}
            for name, keypoints in zip(names, clips):
                frozen = count(keypoints, fps[name])
                readings[name] = {"gap_aware": count_flips(keypoints, fps[name]).flip, "frozen_flip": frozen.flip, "frozen_twist": frozen.twist}
            report["arms"][label] = tally(truth, readings)
            report["own_clips"][label] = {name: {"truth_flip": OWN_FLIPS[name], "gap_aware": readings[f"own__{name}"]["gap_aware"],
                                                 "frozen_flip": readings[f"own__{name}"]["frozen_flip"]}
                                          for name in OWN_FLIPS if f"own__{name}" in readings}
    RESULTS.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("detect", "pose", "score"))
    parser.add_argument("--arm", choices=STORED_ARMS)
    args = parser.parse_args()
    if args.cmd == "pose":
        if not args.arm:
            parser.error("pose needs --arm")
        cmd_pose(args.arm)
    else:
        {"detect": cmd_detect, "score": cmd_score}[args.cmd]()


if __name__ == "__main__":
    main()
