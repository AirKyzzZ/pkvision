from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_construct_rotation as scene  # noqa: E402
from probe_body_twist import JOINTS, steadiest  # noqa: E402

NAMES = scene.JOINTS
LAG_FRAMES, MIN_FRAMES, SAME_FOOTAGE_SECONDS = 1, 10, 0.1


def trunk(points: np.ndarray) -> np.ndarray:
    long, side, front = scene.body({name: points[:, index] for index, name in enumerate(NAMES)})
    return np.stack([side, long, front], -1)


def fitted(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    u, _, v = np.linalg.svd(np.einsum("tji,tjk->ik", a, b))
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v


def degrees(rotations: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((np.trace(rotations, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def scaled(points: np.ndarray) -> np.ndarray:
    points = points - points.mean(1, keepdims=True)
    return points / np.sqrt((points**2).sum(2).mean())


def compared(video: np.ndarray, fps: float, grid: np.ndarray, reference: np.ndarray) -> dict:
    best = None
    for lag in range(-LAG_FRAMES, LAG_FRAMES + 1):
        when = (np.arange(len(video)) + lag) / fps + grid[0]
        held = (when >= grid[0]) & (when <= grid[-1])
        if held.sum() < MIN_FRAMES:
            continue
        a = scaled(video[held])
        b = scaled(np.stack([[np.interp(when[held], grid, reference[:, joint, axis]) for axis in range(3)] for joint in range(len(NAMES))]).transpose(2, 0, 1))
        turn = fitted(a, b)
        error = np.linalg.norm(a @ turn - b, axis=-1).mean()
        if best is None or error < best[0]:
            best = (error, lag, a @ turn, b)
    _, lag, a, b = best
    mine, theirs = trunk(a), trunk(b)
    facing = degrees(np.einsum("tji,tjk->tik", mine, theirs))
    lean = np.degrees(np.arccos(np.clip(scene.dot(mine[:, :, 1], theirs[:, :, 1]), -1, 1)))
    pose = [np.linalg.norm(p @ fitted(p[None], q[None]) - q, axis=-1).mean() for p, q in zip(a, b)]
    return {"lag_frames": lag, "trunk_axis_deg": round(float(np.median(lean)), 1), "orientation_deg": round(float(np.median(facing)), 1), "share_over_90": round(float((facing > 90).mean()), 3), "pose_error": round(float(np.median(pose)), 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--bench", "--poses", "--scenes", "--out"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args()
    folders = {clip["uid"][:8]: clip["uid"] for clip in json.loads((args.scenes / "snapshot.json").read_text())["clips"]}
    rows = []
    for clip in json.loads((args.bench / "manifest.json").read_text())["clips"]:
        held = args.poses / f"{clip['id']}.npz"
        if not held.is_file() or clip["scene"] not in folders:
            continue
        doc, blob = scene.read_glb(args.scenes / "scenes" / folders[clip["scene"]] / "scene.glb")
        animations = scene.performer_animations(doc)
        if not animations:
            continue
        grid, points = scene.positions(doc, blob, animations[0])
        data = np.load(held)
        video = steadiest(data["joints"], data["unc"])[:, [JOINTS[name] for name in NAMES]]
        same = bool(abs((grid[-1] - grid[0]) - len(video) / clip["fps"]) <= SAME_FOOTAGE_SECONDS)
        rows.append({"id": clip["id"], "name": clip["name"], "same_footage": same, **compared(video, clip["fps"], grid, np.stack([points[name] for name in NAMES], 1))})
    kept = [row for row in rows if row["same_footage"]]
    summary = {key: round(float(np.median([row[key] for row in kept])), 2) for key in ("trunk_axis_deg", "orientation_deg", "share_over_90", "pose_error")}
    args.out.write_text(json.dumps({"compared": len(rows), "same_footage": len(kept), "median_on_same_footage": summary, "clips": rows}, indent=1) + "\n")
    print(len(rows), len(kept), summary)


if __name__ == "__main__":
    main()
