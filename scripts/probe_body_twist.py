from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_construct_rotation import MIN_FLIP, body, somersault, twist_about, twist_carried  # noqa: E402

SIZE, ROOM, FIELD_OF_VIEW, BATCH = 384, 1.25, 25.0, 4
JOINTS = {"Hips": 0, "Neck": 12, "Thigh.L": 1, "Thigh.R": 2, "UpperArm.L": 16, "UpperArm.R": 17, "Shin.L": 4, "Shin.R": 5, "Foot.L": 7, "Foot.R": 8}
TORSO = [0, 1, 2, 3, 6, 9, 12, 13, 14, 16, 17]
JUMP_COST, MARGIN_SECONDS = 6.0, 0.04


def turned_back(joints: np.ndarray) -> np.ndarray:
    out = joints.copy()
    for turns in range(4):
        x, y = joints[:, turns, :, 0], joints[:, turns, :, 1]
        for _ in range(turns):
            x, y = -y, x
        out[:, turns, :, 0], out[:, turns, :, 1] = x, y
    return out


def steadiest(joints: np.ndarray, uncertainty: np.ndarray) -> np.ndarray:
    joints = turned_back(joints.astype(float))
    joints = joints - joints[:, :, :1]
    torso = joints[:, :, TORSO]
    own = uncertainty[:, :, TORSO].mean(2)
    own = own / np.median(own)
    scale = np.median(np.linalg.norm(torso[:, :, TORSO.index(12)], axis=-1))
    best, source = own[0].copy(), np.zeros((len(joints), 4), int)
    for now in range(1, len(joints)):
        jump = np.linalg.norm(torso[now][:, None] - torso[now - 1][None], axis=-1).mean(-1) / scale
        reach = best[None] + JUMP_COST * jump
        source[now] = reach.argmin(1)
        best = own[now] + reach.min(1)
    pick = [int(best.argmin())]
    for now in range(len(joints) - 1, 0, -1):
        pick.append(int(source[now][pick[-1]]))
    return joints[np.arange(len(joints)), pick[::-1]]


def turns(joints: np.ndarray, takeoff: int, landing: int, fps: float, flips: float | None = None) -> dict:
    margin = round(MARGIN_SECONDS * fps)
    first, last = max(0, takeoff - 1 - margin), min(len(joints) - 1, landing - 1 + margin)
    points = {name: joints[first : last + 1, index] for name, index in JOINTS.items()}
    long, side, _ = body(points)
    axis, swept = somersault(long)
    flip = float(abs(swept[-1]))
    if flip < MIN_FLIP or flips == 0:
        twist = twist_carried(long, side)[-1]
    else:
        about = twist_about(long, side, axis)
        twist = about[-1] - about[0]
    return {"flip_raw": round(flip, 3), "twist_raw": round(float(abs(twist)), 3), "twist": round(abs(twist) * 2) / 2, "window": [first + 1, last + 1]}


def cmd_pose(args: argparse.Namespace) -> None:
    import cv2
    import torch
    import torchvision  # noqa: F401

    torch._C._jit_set_profiling_executor(False)
    model = torch.jit.load(str(args.model), map_location=args.device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    half = SIZE / ROOM / 2
    box = torch.tensor([[SIZE / 2 - half, SIZE / 2 - half, 2 * half, 2 * half]], device=args.device)
    for folder in sorted(path for path in args.crops.iterdir() if path.is_dir()):
        target = args.out / f"{folder.name}.npz"
        if target.is_file():
            continue
        frames = [cv2.cvtColor(cv2.resize(cv2.imread(str(path)), (SIZE, SIZE)), cv2.COLOR_BGR2RGB) for path in sorted(folder.glob("*.jpg"))]
        joints, uncertainty = [], []
        for start in range(0, len(frames), BATCH):
            stack = np.stack([np.rot90(frame, turn) for frame in frames[start : start + BATCH] for turn in range(4)])
            with torch.inference_mode(), torch.jit.optimized_execution(False):
                found = model.estimate_smpl_batched(torch.from_numpy(stack.copy()).permute(0, 3, 1, 2).to(args.device), [box] * len(stack), default_fov_degrees=FIELD_OF_VIEW, internal_batch_size=16)
            for kept, key in ((joints, "joints3d"), (uncertainty, "joint_uncertainties")):
                values = torch.stack([person[0] for person in found[key]]).float().cpu().numpy()
                kept.append(values.reshape(-1, 4, *values.shape[1:]))
        np.savez_compressed(target, joints=np.concatenate(joints), unc=np.concatenate(uncertainty))
        print(folder.name, len(frames), flush=True)


def cmd_count(args: argparse.Namespace) -> None:
    flights = json.loads(args.flights.read_text())
    speeds = {clip["id"]: float(clip["fps"]) for clip in json.loads((args.bench / "manifest.json").read_text())["clips"]}
    counts = {}
    for name, flight in flights.items():
        held = args.poses / f"{name}.npz"
        if held.is_file():
            data = np.load(held)
            marks = flight.get("twist_pass", flight)
            counts[name] = turns(steadiest(data["joints"], data["unc"]), int(marks["takeoff_frame"]), int(marks["landing_frame"]), speeds[name], float(flight.get("flip") or 0))
    args.out.write_text(json.dumps(counts, indent=1) + "\n")
    print(len(counts), "clips counted")


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    pose = commands.add_parser("pose")
    pose.add_argument("--model", type=Path, required=True)
    pose.add_argument("--crops", type=Path, required=True)
    pose.add_argument("--device", default="cuda")
    pose.set_defaults(run=cmd_pose)
    count = commands.add_parser("count")
    count.add_argument("--bench", type=Path, required=True)
    count.add_argument("--poses", type=Path, required=True)
    count.add_argument("--flights", type=Path, required=True)
    count.set_defaults(run=cmd_count)
    for command in (pose, count):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
