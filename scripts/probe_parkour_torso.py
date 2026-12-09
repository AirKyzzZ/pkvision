#!/usr/bin/env python3
"""Does the diving recipe carry to parkour? Owner-clicked shoulders and hips on parkour frames. (exploratory)

Question: docs/science-superpowers/questions/2026-12-09-parkour-torso-annotation.md

    python scripts/probe_parkour_torso.py sample             frames to label and their neighbours, for data/labeling/torso_2026-12/label.html
    python scripts/probe_parkour_torso.py detect             athlete box and RTMPose-x on each frame
    python scripts/probe_parkour_torso.py pose --arm M       one stored arm on the same boxes
    python scripts/probe_parkour_torso.py score              torso axis against the owner's clicks, once labels.json is in place
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pose.gap_aware import CONF_VALID, TORSO  # noqa: E402
from scripts import probe_rule_counter as november  # noqa: E402
from scripts import probe_skeleton_bakeoff as bakeoff  # noqa: E402
from scripts import probe_skeleton_parkour as readout  # noqa: E402

BLIND = ROOT / "data/labeling/retest_2026-11/queue.json"
PAGE = ROOT / "data/labeling/torso_2026-12"
LABELS = PAGE / "labels.json"
KEYPOINTS = ROOT / "data/keypoints/torso_2026-12"
RESULTS = ROOT / "docs/science-superpowers/probes/2026-12-09-parkour-torso.json"
DETECTED, STORED_ARMS, BASELINE = "C", ("M", "H"), "M"
RIGHT_DEG, FLIPPED_DEG = 20.0, 90.0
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


def target_frames():
    import cv2

    for item in json.loads((PAGE / "items.json").read_text(encoding="utf-8")):
        frame = cv2.imread(str(PAGE / "frames" / f"{item['i']:03d}.jpg"))
        if frame is None:
            sys.exit(f"frame {item['i']} is missing")
        yield frame


def cmd_detect(device: str) -> None:
    from rtmlib import Body

    from scripts.extract_pose import resolve_device

    body = Body(mode="performance", backend="onnxruntime", device=resolve_device(device))
    if device == "cuda" and "CUDAExecutionProvider" not in body.pose_model.session.get_providers():
        sys.exit("the pose model is not on the GPU")
    boxes = np.array([readout.largest_person(body.det_model(frame)) for frame in target_frames()], np.float32).reshape(-1, 4)
    KEYPOINTS.mkdir(parents=True, exist_ok=True)
    np.savez(KEYPOINTS / "boxes.npz", boxes=boxes)
    np.savez(KEYPOINTS / f"{DETECTED}.npz", **bakeoff.pose_frames(body.pose_model, target_frames(), boxes, ("plain",)))
    print(f"{len(boxes)} frames, {int((~boxes.any(1)).sum())} with nobody detected")


def cmd_pose(arm: str, device: str) -> None:
    from scripts.pose_candidates import build

    boxes = np.load(KEYPOINTS / "boxes.npz")["boxes"]
    np.savez(KEYPOINTS / f"{arm}.npz", **bakeoff.pose_frames(build(arm, device), target_frames(), boxes, ("plain",)))
    print(arm, len(boxes))


def torso_axis(points: np.ndarray) -> np.ndarray:
    return points[:2].mean(0) - points[2:].mean(0)


def axis_error(predicted: np.ndarray, clicked: np.ndarray) -> float:
    a, b = torso_axis(predicted), torso_axis(clicked)
    norms = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norms == 0:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(float(a @ b) / norms, -1.0, 1.0))))


def reading(keypoints: np.ndarray, box: np.ndarray, clicked: np.ndarray) -> dict:
    read = bool(box.any() and (keypoints[TORSO, 2] >= CONF_VALID).all())
    error = axis_error(keypoints[TORSO, :2], clicked) if read else None
    return {"read": read, "error": error, "right": read and error <= RIGHT_DEG}


def holds(box: np.ndarray, point: np.ndarray) -> bool:
    return bool(box.any() and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3])


def summary(readings: list[dict], baseline: list[dict]) -> dict:
    errors = [r["error"] for r in readings if r["read"]]
    return {"right": readout.share(sum(r["right"] for r in readings), len(readings)),
            "read": readout.share(sum(r["read"] for r in readings), len(readings)),
            "off_by_over_90": readout.share(sum(error > FLIPPED_DEG for error in errors), len(readings)),
            "median_error_when_read": round(float(np.median(errors)), 1) if errors else None,
            "right_where_baseline_wrong": sum(r["right"] and not b["right"] for r, b in zip(readings, baseline, strict=True)),
            "wrong_where_baseline_right": sum(b["right"] and not r["right"] for r, b in zip(readings, baseline, strict=True))}


def cmd_score() -> None:
    items = json.loads((PAGE / "items.json").read_text(encoding="utf-8"))
    labels = {int(i): label for i, label in json.loads(LABELS.read_text(encoding="utf-8"))["labels"].items()}
    boxes = np.load(KEYPOINTS / "boxes.npz")["boxes"]
    stored = {path.stem: np.load(path)["plain"] for path in sorted(KEYPOINTS.glob("*.npz")) if path.stem != "boxes"}
    seconds = [label["ms"] / 1000 for label in labels.values()]
    report = {"status": "exploratory", "right_within_degrees": RIGHT_DEG, "baseline": BASELINE, "labelled": len(labels),
              "unusable": sum(label["unusable"] for label in labels.values()),
              "left_right_unsure": sum(label["unsure"] and not label["unusable"] for label in labels.values()),
              "median_seconds_per_frame": round(float(np.median(seconds)), 1) if seconds else None,
              "minutes_in_all": round(sum(seconds) / 60, 1), "sets": {}}
    for role in ("test", "train"):
        rows = [item["i"] for item in items if item["role"] == role and item["i"] in labels and not labels[item["i"]]["unusable"]]
        clicked = {i: np.array(labels[i]["points"], np.float32) for i in rows}
        arms = [arm for arm in stored if role == "test" or arm in (DETECTED, *STORED_ARMS)]
        readings = {arm: [reading(stored[arm][i], boxes[i], clicked[i]) for i in rows] for arm in arms}
        report["sets"][role] = {"frames": len(rows),
                                "clicked_torso_outside_box": readout.share(sum(not holds(boxes[i], clicked[i].mean(0)) for i in rows), len(rows)),
                                "arms": {arm: summary(readings[arm], readings[BASELINE]) for arm in arms}}
    RESULTS.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("sample", "detect", "pose", "score"))
    parser.add_argument("--arm", choices=STORED_ARMS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.cmd == "pose":
        if not args.arm:
            parser.error("pose needs --arm")
        cmd_pose(args.arm, args.device)
    elif args.cmd == "detect":
        cmd_detect(args.device)
    else:
        {"sample": cmd_sample, "score": cmd_score}[args.cmd]()


if __name__ == "__main__":
    main()
