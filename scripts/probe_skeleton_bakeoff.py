#!/usr/bin/env python3
"""Which skeleton we could ship comes close to the diver-trained one? Exploratory, development dives only.

Question: docs/science-superpowers/questions/2026-12-07-shippable-skeleton.md. Every arm gets the stored boxes.

    python scripts/probe_skeleton_bakeoff.py fetch             # the 200 development segments, no replacement
    python scripts/probe_skeleton_bakeoff.py weights           # candidate weights under data/external/skeletons
    python scripts/probe_skeleton_bakeoff.py check             # arm H on stored boxes must match its stored skeletons, GPU
    python scripts/probe_skeleton_bakeoff.py pose --arm W      # skeletons of one arm, resumable, GPU
    python scripts/probe_skeleton_bakeoff.py score             # exploratory table against the stored arms H and C
    python scripts/probe_skeleton_bakeoff.py clean             # delete the downloaded segments
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pose.gap_aware import CONF_VALID, TORSO, count_flips  # noqa: E402
from scripts import probe_diving_confirm as confirm  # noqa: E402
from scripts import probe_diving_counter as pilot  # noqa: E402

OUT = pilot.DATA / "bakeoff"
RESULTS = ROOT / "docs/science-superpowers/probes/2026-12-07-skeleton-bakeoff-dev.json"
ARMS = {
    "W": "RTMW-x, Cocktail14, 384x288",
    "V": "ViTPose++ huge, COCO expert",
    "M": "HRNet-w32 MPII, the weights NS-AQA started from, before any diver image",
}
VARIANTS = ("plain", "rot4")
REFERENCE, CONFIDENCE_SCALE = "H", "C"
OFF_SCALE_ARMS = ("W",)


def dive_frames(key: tuple[int, int], ann: dict):
    import cv2

    cap = cv2.VideoCapture(str(pilot.segment(key)))
    first = int(round(pilot.MARGIN_S * pilot.FPS)) if ann[key]["start_frame"] / pilot.FPS >= pilot.MARGIN_S else ann[key]["start_frame"]
    last = first + ann[key]["end_frame"] - ann[key]["start_frame"] + 1
    index = 0
    while index < last:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        if index > first:
            yield frame
    cap.release()


def stored_boxes(key: tuple[int, int]) -> np.ndarray:
    return np.load(confirm.DEVELOPMENT_POSE[REFERENCE] / f"{confirm.name(key)}.npz")["boxes"]


def pose_frames(model, frames, boxes: np.ndarray, variants: tuple[str, ...] = VARIANTS) -> dict[str, np.ndarray]:
    from scripts.probe_rule_counter import _joints, _pose_rotated

    kept = {variant: [] for variant in variants}
    for frame, box in zip(frames, boxes, strict=True):
        if not box.any():
            for variant in variants:
                kept[variant].append(np.zeros((17, 3), np.float32))
            continue
        box = box.tolist()
        plain = _joints(*model(frame, bboxes=[box]))
        kept["plain"].append(plain)
        if "rot4" in variants:
            rotations = [plain] + [_pose_rotated(model, frame, box, angle) for angle in (90, 180, 270)]
            kept["rot4"].append(max(rotations, key=lambda joints: float(joints[:, 2].mean())))
    return {variant: np.stack(poses) if poses else np.zeros((0, 17, 3), np.float32) for variant, poses in kept.items()}


def pose_dive(model, key: tuple[int, int], ann: dict) -> dict[str, np.ndarray]:
    return pose_frames(model, dive_frames(key, ann), stored_boxes(key))


def cmd_fetch() -> None:
    ann, urls = pilot.annotations(), json.loads(pilot.URLS.read_text())
    keys = sorted(confirm.development())
    pilot.VIDEOS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        fetched = list(pool.map(lambda key: any(pilot.fetch_one(key, ann, urls) for _ in range(confirm.FETCH_TRIES)), keys))
    print("fetched", sum(fetched), "of", len(keys), "missing", [confirm.name(k) for k, ok in zip(keys, fetched) if not ok])


def cmd_weights() -> None:
    import hashlib
    import urllib.request
    import zipfile

    from huggingface_hub import snapshot_download

    from scripts import pose_candidates as candidates

    candidates.WEIGHTS.mkdir(parents=True, exist_ok=True)
    for path, url, sha256 in ((candidates.HRNET_MPII, candidates.HRNET_MPII_URL, candidates.HRNET_MPII_SHA256),
                              (candidates.RTMW_ZIP, candidates.RTMW_URL, candidates.RTMW_ZIP_SHA256)):
        if not path.is_file():
            request = urllib.request.Request(url, headers={"User-Agent": "PkVision research crawler"})
            with urllib.request.urlopen(request, timeout=600) as response, open(path, "wb") as handle:
                while chunk := response.read(1 << 20):
                    handle.write(chunk)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            sys.exit(f"{path} is not the registered file")
    if not candidates.RTMW_ONNX.is_file():
        with zipfile.ZipFile(candidates.RTMW_ZIP) as archive:
            archive.extractall(candidates.RTMW_ONNX.parent)
    snapshot_download(candidates.VITPOSE, revision=candidates.VITPOSE_REVISION)
    print("weights ready", candidates.RTMW_ONNX.is_file())


def cmd_check() -> None:
    from scripts.pose_candidates import build

    ann, model, failed = pilot.annotations(), build(REFERENCE), False
    for key in sorted(confirm.development())[:confirm.CHECK_DIVES]:
        old = np.load(confirm.DEVELOPMENT_POSE[REFERENCE] / f"{confirm.name(key)}.npz")[REFERENCE]
        new = pose_dive(model, key, ann)["plain"]
        shift = float(np.median(np.abs(new[:, TORSO, :2] - old[:, TORSO, :2])))
        flips = (count_flips(old, pilot.FPS).flip, count_flips(new, pilot.FPS).flip)
        ok = shift <= confirm.CHECK_MAX_SHIFT_PX and flips[0] == flips[1]
        failed |= not ok
        print(f"{confirm.name(key)}: median torso shift {shift:.3f} px, flips {flips[0]} then {flips[1]}: {'ok' if ok else 'DIFFERENT'}")
    if failed:
        sys.exit("the re-fetched segments do not reproduce the stored skeletons")
    (OUT / "check").mkdir(parents=True, exist_ok=True)
    (OUT / "check" / "passed.txt").write_text("stored skeletons reproduced\n")
    print("stored skeletons reproduced")


def cmd_pose(arm: str) -> None:
    from scripts.pose_candidates import build

    ann, model = pilot.annotations(), build(arm)
    (OUT / arm).mkdir(parents=True, exist_ok=True)
    for key in sorted(confirm.development()):
        out = OUT / arm / f"{confirm.name(key)}.npz"
        if out.is_file():
            continue
        if not pilot.segment(key).is_file():
            sys.exit(f"segment missing for {confirm.name(key)}")
        part = out.with_suffix(".part")
        with open(part, "wb") as handle:
            np.savez(handle, **pose_dive(model, key, ann))
        part.replace(out)
        print(out.name, flush=True)


def torso_share(keypoints: np.ndarray) -> float:
    return float((keypoints[:, TORSO, 2].min(1) >= CONF_VALID).mean()) if len(keypoints) else 0.0


def torso_confidence_p95(dives: list[np.ndarray]) -> float:
    confidence = np.concatenate([keypoints[:, TORSO, 2].ravel() for keypoints in dives])
    return float(np.percentile(confidence[confidence > 0], 95))


def rescaled(dives: list[np.ndarray], factor: float) -> list[np.ndarray]:
    return [np.concatenate([keypoints[:, :, :2], keypoints[:, :, 2:] * factor], 2) for keypoints in dives]


def summarise(true: list[float], predicted: list, reference: list, torso: list[float]) -> dict:
    n = len(true)
    right = [p == t for p, t in zip(predicted, true)]
    reference_right = [r == t for r, t in zip(reference, true)]
    return {
        "exact": round(sum(right) / n, 3),
        "interval_95": confirm.wilson(sum(right), n),
        "answered": sum(p is not None for p in predicted),
        "within_half": round(sum(p is not None and abs(p - t) <= 0.5 for p, t in zip(predicted, true)) / n, 3),
        "by_somersault": {str(v): f"{sum(ok for ok, t in zip(right, true) if t == v)}/{true.count(v)}" for v in sorted(set(true))},
        "only_reference": sum(r and not a for a, r in zip(right, reference_right)),
        "only_arm": sum(a and not r for a, r in zip(right, reference_right)),
        "torso_frames": round(float(np.mean(torso)), 3),
    }


def cmd_score() -> None:
    ann = pilot.annotations()
    keys = sorted(confirm.development())
    names = [f"{confirm.name(key)}.npz" for key in keys]
    true = [ann[key]["ss_no"] / 2 for key in keys]
    series = {arm: [np.load(confirm.DEVELOPMENT_POSE[arm] / name)[arm] for name in names] for arm in confirm.ARMS}
    incomplete, factors = {}, {}
    for arm in ARMS:
        done = sum((OUT / arm / name).is_file() for name in names)
        if done < len(names):
            incomplete[arm] = done
            continue
        for variant in VARIANTS:
            dives = [np.load(OUT / arm / name)[variant] for name in names]
            if arm in OFF_SCALE_ARMS:
                factors[f"{arm}_{variant}"] = round(torso_confidence_p95(series[CONFIDENCE_SCALE]) / torso_confidence_p95(dives), 4)
                dives = rescaled(dives, factors[f"{arm}_{variant}"])
            series[f"{arm}_{variant}"] = dives
    flips = {label: [count_flips(keypoints, pilot.FPS).flip for keypoints in dives] for label, dives in series.items()}
    report = {"n": len(keys), "status": "exploratory, development dives, tuned numbers", "reference": REFERENCE, "models": ARMS,
              "incomplete": incomplete, "confidence_factors": factors,
              "arms": {label: summarise(true, flips[label], flips[REFERENCE], [torso_share(k) for k in dives]) for label, dives in series.items()}}
    RESULTS.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def cmd_clean() -> None:
    for path in pilot.VIDEOS.glob("*.mp4"):
        path.unlink()
    print("segments deleted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("fetch", "weights", "check", "pose", "score", "clean"))
    parser.add_argument("--arm", choices=tuple(ARMS))
    args = parser.parse_args()
    if args.cmd == "pose":
        if not args.arm:
            parser.error("pose needs --arm")
        cmd_pose(args.arm)
    else:
        {"fetch": cmd_fetch, "weights": cmd_weights, "check": cmd_check, "score": cmd_score, "clean": cmd_clean}[args.cmd]()


if __name__ == "__main__":
    main()
