#!/usr/bin/env python3
"""Do the diver-trained skeleton and the gap-aware counter hold on fresh dives? Pre-registered 2026-12-03.

Fresh MTL-AQA dives, outside the 200 development dives. Data stays under data/external/ (gitignored).

    python scripts/probe_diving_confirm.py sample            # the frozen fresh list, no download
    python scripts/probe_diving_confirm.py fetch             # dive segments from the source videos
    python scripts/probe_diving_confirm.py check             # reproduce two development skeletons, GPU
    python scripts/probe_diving_confirm.py pose              # skeletons of both arms, resumable, GPU
    python scripts/probe_diving_confirm.py score             # verdict against the frozen rule
    python scripts/probe_diving_confirm.py clean             # delete the downloaded segments
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pose.gap_aware import TORSO, count_flips  # noqa: E402
from core.pose.rule_counters import count  # noqa: E402
from scripts import probe_diving_counter as pilot  # noqa: E402

DEVELOPMENT = ROOT / "docs/science-superpowers/probes/2026-11-26-diving-counter-dev-dives.json"
RESULTS = ROOT / "docs/science-superpowers/probes/2026-12-03-diving-confirm-results.json"
CONFIRM = pilot.DATA / "confirm"
VIDEOS, POSE, CHECK = CONFIRM / "videos", CONFIRM / "pose", CONFIRM / "check"
DEVELOPMENT_POSE = {"H": pilot.DATA / "pose_hrnet", "C": pilot.POSE}
QUOTA = {4: 35, 5: 45, 6: 35, 7: 45, 9: 40}
ARMS = ("H", "C")
PASS, FAIL = 0.80, 0.60
MIN_GAIN, ALPHA = 0.10, 0.01
FETCH_TRIES = 3
CHECK_DIVES, CHECK_MAX_SHIFT_PX = 2, 1.0


def order(key: tuple[int, int]) -> str:
    return hashlib.sha1(f"mtl-confirm:{key[0]}:{key[1]}".encode()).hexdigest()


def name(key: tuple[int, int]) -> str:
    return f"{key[0]:02d}_{key[1]:03d}"


def development() -> set[tuple[int, int]]:
    return {tuple(k) for k in json.loads(DEVELOPMENT.read_text())}


def fresh(ann: dict, used: set, unavailable: set = frozenset()) -> list[tuple[int, int]]:
    pool = sorted((k for k in ann if k[0] in pilot.VIDEOS_720P and k not in used and k not in unavailable), key=order)
    return [k for half_turns, quota in QUOTA.items() for k in [d for d in pool if ann[d]["ss_no"] == half_turns][:quota]]


def unavailable() -> set[tuple[int, int]]:
    path = CONFIRM / "unavailable.json"
    own = {tuple(k) for k in json.loads(path.read_text())} if path.exists() else set()
    return own | pilot.unavailable()


def final_sample(ann: dict) -> list[tuple[int, int]]:
    return fresh(ann, development(), unavailable())


def cmd_fetch() -> None:
    VIDEOS.mkdir(parents=True, exist_ok=True)
    ann, urls, used = pilot.annotations(), json.loads(pilot.URLS.read_text()), development()
    missing = unavailable()

    def fetched_count() -> int:
        return sum(pilot.segment(k, VIDEOS).is_file() for k in fresh(ann, used, missing))

    while True:
        todo = [k for k in fresh(ann, used, missing) if not pilot.segment(k, VIDEOS).is_file()]
        if not todo:
            break
        with ThreadPoolExecutor(4) as pool:
            fetched = list(pool.map(lambda key: any(pilot.fetch_one(key, ann, urls, VIDEOS) for _ in range(FETCH_TRIES)), todo))
        missing |= {key for key, ok in zip(todo, fetched) if not ok}
        (CONFIRM / "unavailable.json").write_text(json.dumps(sorted(missing - pilot.unavailable())))
        print(f"{fetched_count()}/{sum(QUOTA.values())}", flush=True)
    print("fetched", fetched_count(), "unavailable", len(missing - pilot.unavailable()))


def pose_dives(keys: list[tuple[int, int]], ann: dict, videos: Path, out_dir: Path) -> None:
    import cv2
    from rtmlib import Body

    from scripts.diver_pose import DiverPose
    from scripts.extract_pose import resolve_device
    from scripts.probe_rule_counter import _joints, _pose_rotated

    out_dir.mkdir(parents=True, exist_ok=True)
    body = Body(mode="performance", backend="onnxruntime", device=resolve_device("cuda"))
    if "CUDAExecutionProvider" not in body.pose_model.session.get_providers():
        sys.exit("the pose model is not on the GPU")
    diver = DiverPose("cuda")
    for key in keys:
        out = out_dir / f"{name(key)}.npz"
        if out.is_file():
            continue
        if not pilot.segment(key, videos).is_file():
            sys.exit(f"segment missing for {name(key)}")
        cap = cv2.VideoCapture(str(pilot.segment(key, videos)))
        first = int(round(pilot.MARGIN_S * pilot.FPS)) if ann[key]["start_frame"] / pilot.FPS >= pilot.MARGIN_S else ann[key]["start_frame"]
        length = ann[key]["end_frame"] - ann[key]["start_frame"] + 1
        arms = {arm: [] for arm in ARMS}
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok or index >= first + length:
                break
            index += 1
            if index <= first:
                continue
            boxes = body.det_model(frame)
            if boxes is None or len(boxes) == 0:
                for arm in ARMS:
                    arms[arm].append(np.zeros((17, 3), np.float32))
                continue
            box = max((list(map(float, b[:4])) for b in boxes), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            kp, sc = body.pose_model(frame, bboxes=[box])
            rotations = [_joints(kp, sc)] + [_pose_rotated(body.pose_model, frame, box, a) for a in (90, 180, 270)]
            arms["C"].append(max(rotations, key=lambda j: float(j[:, 2].mean())))
            arms["H"].append(diver(frame, box))
        cap.release()
        np.savez(out, **{arm: np.stack(v) if v else np.zeros((0, 17, 3), np.float32) for arm, v in arms.items()})
        print(out.name, len(arms["H"]), flush=True)


def cmd_check() -> None:
    ann = pilot.annotations()
    keys = sorted(development())[:CHECK_DIVES]
    for stale in CHECK.glob("*.npz"):
        stale.unlink()
    pose_dives(keys, ann, pilot.VIDEOS, CHECK)
    failed = False
    for key in keys:
        new = np.load(CHECK / f"{name(key)}.npz")
        for arm in ARMS:
            old = np.load(DEVELOPMENT_POSE[arm] / f"{name(key)}.npz")[arm]
            same_frames = old.shape == new[arm].shape
            shift = float(np.median(np.abs(new[arm][:, TORSO, :2] - old[:, TORSO, :2]))) if same_frames else float("inf")
            flips = (count_flips(old, pilot.FPS).flip, count_flips(new[arm], pilot.FPS).flip)
            ok = same_frames and shift <= CHECK_MAX_SHIFT_PX and flips[0] == flips[1]
            failed |= not ok
            print(f"{name(key)} arm {arm}: median torso shift {shift:.3f} px, flips {flips[0]} then {flips[1]}: {'ok' if ok else 'DIFFERENT'}")
    if failed:
        sys.exit("the development skeletons are not reproduced")
    print("development skeletons reproduced")


def wilson(right: int, n: int) -> tuple[float, float]:
    z = 1.959964
    centre = (right + z * z / 2) / (n + z * z)
    half = z * math.sqrt(right * (n - right) / n + z * z / 4) / (n + z * z)
    return round(centre - half, 3), round(centre + half, 3)


def mcnemar(only_first: int, only_second: int) -> float:
    discordant = only_first + only_second
    if discordant == 0:
        return 1.0
    return min(1.0, sum(math.comb(discordant, i) for i in range(min(only_first, only_second) + 1)) / 2 ** (discordant - 1))


def verdict(exact: float) -> str:
    if exact >= PASS:
        return "chain validated for somersaults"
    if exact < FAIL:
        return "chain fails"
    return "inconclusive"


def score(rows: list[dict]) -> dict:
    n = len(rows)
    right = {arm: [r[arm] == r["true"] for r in rows] for arm in ARMS}
    report = {"n": n, "constant": round(Counter(r["true"] for r in rows).most_common(1)[0][1] / n, 3), "arms": {}}
    for arm in ARMS:
        report["arms"][arm] = {
            "exact": round(sum(right[arm]) / n, 3),
            "interval_95": wilson(sum(right[arm]), n),
            "answered": sum(r[arm] is not None for r in rows),
            "within_half": round(sum(r[arm] is not None and abs(r[arm] - r["true"]) <= 0.5 for r in rows) / n, 3),
            "by_somersault": {str(v): f"{sum(ok for ok, r in zip(right[arm], rows) if r['true'] == v)}/{sum(r['true'] == v for r in rows)}"
                              for v in sorted({r["true"] for r in rows})},
            "frozen_counter_exact": round(sum(r[f"{arm}_frozen"] == r["true"] for r in rows) / n, 3),
            "twist_exact_frozen_rule": round(sum(r[f"{arm}_twist"] == r["true_twist"] for r in rows) / n, 3),
        }
    only_h = sum(h and not c for h, c in zip(right["H"], right["C"]))
    only_c = sum(c and not h for h, c in zip(right["H"], right["C"]))
    p = mcnemar(only_h, only_c)
    gain = (sum(right["H"]) - sum(right["C"])) / n
    report["paired"] = {"only_H": only_h, "only_C": only_c, "gain": round(gain, 3), "p": p,
                        "skeleton_is_the_lever": bool(gain >= MIN_GAIN and p < ALPHA)}
    report["verdict"] = verdict(sum(right["H"]) / n)
    return report


def cmd_score() -> None:
    ann = pilot.annotations()
    rows = []
    for key in final_sample(ann):
        path = POSE / f"{name(key)}.npz"
        if not path.is_file():
            sys.exit(f"skeletons missing for {name(key)}: no score before every sampled dive is posed")
        data = np.load(path)
        row = {"true": ann[key]["ss_no"] / 2, "true_twist": ann[key]["tw_no"] / 2}
        for arm in ARMS:
            frozen = count(data[arm], pilot.FPS)
            row[arm] = count_flips(data[arm], pilot.FPS).flip
            row[f"{arm}_frozen"], row[f"{arm}_twist"] = frozen.flip, frozen.twist
        rows.append(row)
    report = score(rows)
    RESULTS.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def cmd_sample() -> None:
    ann = pilot.annotations()
    chosen = final_sample(ann)
    print(json.dumps({"dives": len(chosen), "by_somersault": dict(sorted(Counter(ann[k]["ss_no"] / 2 for k in chosen).items())),
                      "by_twist": dict(sorted(Counter(ann[k]["tw_no"] / 2 for k in chosen).items())),
                      "by_video": dict(sorted(Counter(k[0] for k in chosen).items())),
                      "frames": sum(ann[k]["end_frame"] - ann[k]["start_frame"] + 1 for k in chosen)}, indent=1))


def cmd_pose() -> None:
    ann = pilot.annotations()
    pose_dives(final_sample(ann), ann, VIDEOS, POSE)


def cmd_clean() -> None:
    for path in VIDEOS.glob("*.mp4"):
        path.unlink()
    print("segments deleted")


def main() -> None:
    commands = {"sample": cmd_sample, "fetch": cmd_fetch, "check": cmd_check, "pose": cmd_pose, "score": cmd_score, "clean": cmd_clean}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=tuple(commands))
    commands[parser.parse_args().cmd]()


if __name__ == "__main__":
    main()
