"""How many annotated diving images does a diver-level skeleton need? (exploratory)

Question: docs/science-superpowers/questions/2026-12-07-pose-learning-curve.md

  python scripts/probe_pose_curve.py prepare               SMART diving frames -> cached crops and joints
  python scripts/probe_pose_curve.py bench                 batch size that fits beside the other users of the card
  python scripts/probe_pose_curve.py train --n 300 --seed 0
  python scripts/probe_pose_curve.py pose --n 300 --seed 0
  python scripts/probe_pose_curve.py score

SMART (Chen et al., SportsCap, IJCV 2021) is CC BY-NC-SA 4.0: it stays under data/external/smart, with the weights trained on it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pose.gap_aware import count_flips  # noqa: E402
from scripts import probe_diving_confirm as confirm  # noqa: E402
from scripts import probe_diving_counter as pilot  # noqa: E402
from scripts import probe_skeleton_bakeoff as bakeoff  # noqa: E402

SMART = ROOT / "data/external/smart"
ARCHIVE, RAW = SMART / "SportsCap_Dataset_SMART_v1.zip", SMART / "raw/SportsCap_Dataset_SMART_v1"
SMART_TO_MPII = {11: 0, 10: 1, 9: 2, 12: 3, 13: 4, 14: 5, 8: 6, 1: 7, 4: 10, 3: 11, 2: 12, 5: 13, 6: 14, 7: 15}
SMART_TORSO, SMART_MISSING = [2, 5, 9, 12], 2
RUNS = SMART / "runs"
OUT = pilot.DATA / "curve"
RESULTS = ROOT / "docs/science-superpowers/probes/2026-12-07-pose-learning-curve.json"
SIZES, SEEDS = (30, 100, 300, 1000, 3000), (0, 1)
POOL, VALIDATION, VALIDATION_SEED = 3000, 500, 0
SAMPLES = 128_000
CACHE, INPUT, HEATMAP, SIGMA = 512, 256, 64, 2.0
BOX_PAD, CROP_MARGIN = 1.2, 1.25
ROTATION, ROTATION_SHARE, SCALE = 30.0, 0.6, 0.25
FLIP_PAIRS = ((0, 5), (1, 4), (2, 3), (10, 15), (11, 14), (12, 13))
BATCHES, MEMORY_LIMIT_MIB = (8, 16, 24, 32), 3000
BASE_LR, BASE_BATCH, LR_DROPS = 1e-3, 64, (0.8, 0.95)
CHECKPOINT_EVERY, VALIDATE_EVERY, HIT_PX = 500, 1000, 10.0
DEVICE = "cuda"
REFERENCES = {"M_plain": (bakeoff.OUT / "M", "plain"), "H": (confirm.DEVELOPMENT_POSE["H"], "H")}


def arm(n: int, seed: int) -> str:
    return f"n{n}_s{seed}"


def person_box(joints: np.ndarray) -> tuple[float, float, float]:
    seen = joints[joints[:, 2] > 0, :2]
    (x0, y0), (x1, y1) = seen.min(0), seen.max(0)
    return (x0 + x1) / 2, (y0 + y1) / 2, CROP_MARGIN * BOX_PAD * max(x1 - x0, y1 - y0)


def cache_matrix(joints: np.ndarray) -> np.ndarray:
    cx, cy, side = person_box(joints)
    scale = INPUT / side
    return np.array([[scale, 0, CACHE / 2 - cx * scale], [0, scale, CACHE / 2 - cy * scale]], np.float32)


def moved(joints: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    out = joints.astype(np.float32).copy()
    out[:, :2] = joints[:, :2] @ matrix[:, :2].T + matrix[:, 2]
    return out


def augment_matrix(rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    zoom_out = float(np.clip(1 + rng.standard_normal() * SCALE, 1 - SCALE, 1 + SCALE))
    angle = float(np.clip(rng.standard_normal() * ROTATION, -2 * ROTATION, 2 * ROTATION)) if rng.random() <= ROTATION_SHARE else 0.0
    cos, sin, centre = np.cos(np.radians(angle)) / zoom_out, np.sin(np.radians(angle)) / zoom_out, CACHE / 2
    matrix = np.array([[cos, sin, INPUT / 2 - cos * centre - sin * centre], [-sin, cos, INPUT / 2 + sin * centre - cos * centre]], np.float32)
    return matrix, bool(rng.random() < 0.5)


def centre_matrix() -> np.ndarray:
    return np.array([[1, 0, INPUT / 2 - CACHE / 2], [0, 1, INPUT / 2 - CACHE / 2]], np.float32)


def mirrored(image: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = joints.copy()
    out[:, 0] = INPUT - 1 - out[:, 0]
    for left, right in FLIP_PAIRS:
        out[[left, right]] = out[[right, left]]
    return image[:, ::-1], out


def sample(crop: np.ndarray, joints: np.ndarray, matrix: np.ndarray, flip: bool) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    image, placed = cv2.warpAffine(crop, matrix, (INPUT, INPUT), flags=cv2.INTER_LINEAR), moved(joints, matrix)
    if flip:
        image, placed = mirrored(image, placed)
    inside = (placed[:, 0] >= 0) & (placed[:, 0] < INPUT) & (placed[:, 1] >= 0) & (placed[:, 1] < INPUT)
    placed[:, 2] = (placed[:, 2] > 0) & inside
    return np.ascontiguousarray(image), placed


def split(videos: list[str], frames_per_video: dict[str, int]) -> tuple[list[str], list[str]]:
    order = [videos[i] for i in np.random.default_rng(VALIDATION_SEED).permutation(len(videos))]
    held, count = [], 0
    while count < VALIDATION:
        held.append(order.pop())
        count += frames_per_video[held[-1]]
    return sorted(order), sorted(held)


def to_mpii(joints: np.ndarray) -> np.ndarray:
    out = np.zeros((16, 3), np.float32)
    for smart, mpii in SMART_TO_MPII.items():
        out[mpii] = joints[smart]
    return out


def labelled_frames(clips: list[dict], available: set[str]) -> list[tuple[str, str, np.ndarray]]:
    frames = {}
    for clip in clips:
        for frame in clip["frames"]:
            joints = np.array(frame["joints"], np.float32)
            if joints.shape == (25, 3) and frame["img_name"] in available and (joints[SMART_TORSO, 2] != SMART_MISSING).all():
                joints[:, 2] = joints[:, 2] != SMART_MISSING
                frames.setdefault(frame["img_name"], (str(clip["VideoName"]), frame["img_name"], joints))
    return list(frames.values())


def chosen(frames: list[tuple[str, str, np.ndarray]]) -> dict[str, list[int]]:
    per_video = Counter(video for video, _, _ in frames)
    _, held = split(sorted(per_video), per_video)
    held_frames = [i for i, (video, _, _) in enumerate(frames) if video in held]
    pool_frames = [i for i, (video, _, _) in enumerate(frames) if video not in held]
    picks = {"held": [held_frames[i] for i in np.random.default_rng(VALIDATION_SEED).permutation(len(held_frames))[:VALIDATION]]}
    for seed in SEEDS:
        picks[f"pool_s{seed}"] = [pool_frames[i] for i in np.random.default_rng(seed).permutation(len(pool_frames))[:POOL]]
    return picks


def archived_images() -> set[str]:
    listing = subprocess.run(["7z", "l", "-ba", "-slt", str(ARCHIVE)], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return {line.rsplit("\\", 1)[-1] for line in listing.splitlines() if line.startswith("Path = ") and line.endswith(".jpg")}


def cmd_prepare() -> None:
    import cv2

    clips = json.loads((RAW / "annotations/Table_VideoInfo_diving.json").read_text(encoding="utf-8"))
    frames = labelled_frames(clips, archived_images())
    picks = chosen(frames)
    wanted = SMART / "extract.txt"
    wanted.write_text("\n".join(f"SportsCap_Dataset_SMART_v1\\images\\{name}" for name in sorted({frames[i][1] for rows in picks.values() for i in rows})), encoding="utf-8")
    subprocess.run(["7z", "x", "-y", "-aos", "-scsUTF-8", f"-o{SMART / 'raw'}", str(ARCHIVE), f"@{wanted}"], check=True, stdout=subprocess.DEVNULL)
    for label, rows in picks.items():
        crops, joints = np.zeros((len(rows), CACHE, CACHE, 3), np.uint8), np.zeros((len(rows), 16, 3), np.float32)
        for row, index in enumerate(rows):
            _, name, smart = frames[index]
            image = cv2.imread(str(RAW / "images" / name))
            if image is None:
                sys.exit(f"unreadable image {name}")
            matrix = cache_matrix(smart)
            crops[row] = cv2.warpAffine(image, matrix, (CACHE, CACHE), flags=cv2.INTER_LINEAR)
            joints[row] = moved(to_mpii(smart), matrix)
        np.save(SMART / f"{label}_crops.npy", crops)
        np.save(SMART / f"{label}_joints.npy", joints)
    summary = {"eligible_frames": len(frames), "videos": len({video for video, _, _ in frames}),
               "frames_by_video": {label: dict(sorted(Counter(frames[i][0] for i in rows).items())) for label, rows in picks.items()},
               "shared_by_both_pools": len(set(picks["pool_s0"]) & set(picks["pool_s1"]))}
    (SMART / "selection.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def learning_rate(done: int, steps: int, batch: int) -> float:
    return BASE_LR * batch / BASE_BATCH * 0.1 ** sum(done >= share * steps for share in LR_DROPS)


def torso_joints() -> list[int]:
    from scripts.diver_pose import MPII_TO_COCO

    return [mpii for mpii, coco in MPII_TO_COCO.items() if coco != 0]


def gpu_used_mib() -> int:
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout.split()[0])


def network():
    from scripts.diver_pose import DiverPose
    from scripts.pose_candidates import HRNET_MPII, HRNET_MPII_SHA256

    return DiverPose(DEVICE, HRNET_MPII, HRNET_MPII_SHA256).model


def to_input(images: np.ndarray, device: str):
    import torch

    from scripts.diver_pose import MEAN, STD

    batch = (images[..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).to(device)


def heatmap_loss(predicted, joints):
    import torch

    grid = torch.arange(HEATMAP, device=predicted.device, dtype=torch.float32)
    x, y, seen = joints[..., 0] / (INPUT / HEATMAP), joints[..., 1] / (INPUT / HEATMAP), joints[..., 2]
    target = torch.exp(-((grid[None, None, None, :] - x[..., None, None]) ** 2 + (grid[None, None, :, None] - y[..., None, None]) ** 2) / (2 * SIGMA**2))
    return 0.5 * (((predicted.float() - target) * seen[..., None, None]) ** 2).mean()


def step_on(model, optimizer, scaler, images, joints) -> float:
    import torch

    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(DEVICE, dtype=torch.float16):
        predicted = model(images)
    loss = heatmap_loss(predicted, joints)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return float(loss)


def cmd_bench() -> None:
    import torch

    out, partial = RUNS / "bench.json", RUNS / "bench.partial.json"
    if out.is_file():
        print(out.read_text())
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    state = json.loads(partial.read_text()) if partial.is_file() else {"trying": None, "measured": {}}
    measured = state["measured"]
    torch.backends.cudnn.benchmark = False
    model = network().train()
    optimizer, scaler = torch.optim.Adam(model.parameters(), lr=1e-5), torch.amp.GradScaler(DEVICE)
    for batch in BATCHES:
        if str(batch) in measured:
            continue
        if state["trying"] == batch:
            break
        partial.write_text(json.dumps({"trying": batch, "measured": measured}), encoding="utf-8")
        torch.cuda.reset_peak_memory_stats()
        images = torch.randn(batch, 3, INPUT, INPUT, device=DEVICE)
        joints = torch.rand(batch, 16, 3, device=DEVICE) * torch.tensor([INPUT, INPUT, 1.0], device=DEVICE)
        for _ in range(10):
            step_on(model, optimizer, scaler, images, joints)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(30):
            step_on(model, optimizer, scaler, images, joints)
        torch.cuda.synchronize()
        reserved = torch.cuda.max_memory_reserved() / 2**20
        measured[str(batch)] = {"images_per_s": round(30 * batch / (time.perf_counter() - started), 1), "reserved_mib": round(reserved), "card_mib": gpu_used_mib()}
        partial.write_text(json.dumps({"trying": None, "measured": measured}), encoding="utf-8")
        print(batch, measured[str(batch)], flush=True)
        following = BATCHES[BATCHES.index(batch) + 1] if batch != BATCHES[-1] else None
        if following and measured[str(batch)]["card_mib"] - reserved + reserved * following / batch > MEMORY_LIMIT_MIB:
            break
    fitting = [int(batch) for batch, m in measured.items() if m["card_mib"] <= MEMORY_LIMIT_MIB]
    if not fitting:
        sys.exit("no batch size fits under the memory limit")
    out.write_text(json.dumps({"batch": max(fitting), "limit_mib": MEMORY_LIMIT_MIB, "measured": measured}, indent=1), encoding="utf-8")
    print(out.read_text())


def hits(model, crops: np.ndarray, joints: np.ndarray) -> dict:
    import torch

    model.eval()
    matrix, torso, near, torso_near = centre_matrix(), torso_joints(), [], []
    with torch.no_grad():
        for start in range(0, len(crops), 32):
            pairs = [sample(crop, placed, matrix, False) for crop, placed in zip(crops[start:start + 32], joints[start:start + 32])]
            with torch.autocast(DEVICE, dtype=torch.float16):
                heat = model(to_input(np.stack([image for image, _ in pairs]), DEVICE)).float()
            peak = heat.flatten(2).argmax(2).cpu().numpy()
            found = np.stack([peak % HEATMAP, peak // HEATMAP], 2) * (INPUT / HEATMAP)
            truth = np.stack([placed for _, placed in pairs])
            close = np.linalg.norm(found - truth[..., :2], axis=2) <= HIT_PX
            near.append(close[truth[..., 2] > 0])
            torso_near.append(close[:, torso][truth[:, torso, 2] > 0])
    model.train()
    return {"joints_within_10px": round(float(np.concatenate(near).mean()), 4), "torso_within_10px": round(float(np.concatenate(torso_near).mean()), 4)}


def cmd_train(n: int, seed: int) -> None:
    import torch

    run = RUNS / arm(n, seed)
    if (run / "report.json").is_file():
        return
    run.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    batch = json.loads((RUNS / "bench.json").read_text())["batch"]
    steps = SAMPLES // batch
    crops = np.ascontiguousarray(np.load(SMART / f"pool_s{seed}_crops.npy", mmap_mode="r")[:n])
    joints = np.load(SMART / f"pool_s{seed}_joints.npy")[:n]
    held_crops, held_joints = np.load(SMART / "held_crops.npy"), np.load(SMART / "held_joints.npy")
    model = network().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate(0, steps, batch))
    scaler, rng = torch.amp.GradScaler(DEVICE), np.random.default_rng(seed)
    done, curve, seconds = 0, {}, 0.0
    if (run / "state.pt").is_file():
        state = torch.load(run / "state.pt", map_location=DEVICE, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["rng"]
        done, curve, seconds = state["done"], state["curve"], state["seconds"]
    if done == 0:
        curve["0"] = hits(model, held_crops, held_joints)
        print(0, curve["0"], flush=True)
    started = time.perf_counter()
    while done < steps:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(done, steps, batch)
        pairs = [sample(crops[i], joints[i], *augment_matrix(rng)) for i in rng.integers(0, n, batch)]
        images = to_input(np.stack([image for image, _ in pairs]), DEVICE)
        loss = step_on(model, optimizer, scaler, images, torch.from_numpy(np.stack([placed for _, placed in pairs])).to(DEVICE))
        done += 1
        if done % VALIDATE_EVERY == 0 or done == steps:
            curve[str(done)] = {"loss": round(loss, 6), **hits(model, held_crops, held_joints)}
            print(done, curve[str(done)], flush=True)
        if done % CHECKPOINT_EVERY == 0 or done == steps:
            elapsed = seconds + time.perf_counter() - started
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "rng": rng.bit_generator.state, "done": done, "curve": curve, "seconds": elapsed}, run / "state.part")
            (run / "state.part").replace(run / "state.pt")
            (run / "progress").mkdir(exist_ok=True)
            (run / "progress" / f"{done:06d}").touch()
    torch.save(model.state_dict(), run / "weights.pth")
    report = {"n": n, "seed": seed, "batch": batch, "steps": steps, "samples": steps * batch, "learning_rate": learning_rate(0, steps, batch),
              "training_seconds": round(seconds + time.perf_counter() - started), "held_out": curve,
              "weights_sha256": hashlib.sha256((run / "weights.pth").read_bytes()).hexdigest()}
    (run / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (run / "state.pt").unlink()
    print(json.dumps(report, indent=1))


def cmd_pose(n: int, seed: int) -> None:
    from scripts.diver_pose import DiverPose
    from scripts.pose_candidates import BoxPose

    run = RUNS / arm(n, seed)
    model = BoxPose(DiverPose(DEVICE, run / "weights.pth", json.loads((run / "report.json").read_text())["weights_sha256"]))
    ann = pilot.annotations()
    (OUT / arm(n, seed)).mkdir(parents=True, exist_ok=True)
    for key in sorted(confirm.development()):
        out = OUT / arm(n, seed) / f"{confirm.name(key)}.npz"
        if out.is_file():
            continue
        if not pilot.segment(key).is_file():
            sys.exit(f"segment missing for {confirm.name(key)}")
        part = out.with_suffix(".part")
        with open(part, "wb") as handle:
            np.savez(handle, **bakeoff.pose_frames(model, bakeoff.dive_frames(key, ann), bakeoff.stored_boxes(key), ("plain",)))
        part.replace(out)
        print(out.name, flush=True)


def cmd_score() -> None:
    ann = pilot.annotations()
    keys = sorted(confirm.development())
    names = [f"{confirm.name(key)}.npz" for key in keys]
    true = [ann[key]["ss_no"] / 2 for key in keys]
    series = {label: [np.load(folder / name)[field] for name in names] for label, (folder, field) in REFERENCES.items()}
    runs = {}
    for seed in SEEDS:
        for n in SIZES:
            report = RUNS / arm(n, seed) / "report.json"
            if report.is_file() and all((OUT / arm(n, seed) / name).is_file() for name in names):
                series[arm(n, seed)] = [np.load(OUT / arm(n, seed) / name)["plain"] for name in names]
                runs[arm(n, seed)] = json.loads(report.read_text())
    flips = {label: [count_flips(keypoints, pilot.FPS).flip for keypoints in dives] for label, dives in series.items()}
    report = {"n_dives": len(keys), "status": "exploratory, development dives, tuned numbers", "reference": "H",
              "bench": json.loads((RUNS / "bench.json").read_text()), "runs": runs,
              "arms": {label: bakeoff.summarise(true, flips[label], flips["H"], [bakeoff.torso_share(k) for k in dives]) for label, dives in series.items()}}
    RESULTS.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("prepare", "bench", "train", "pose", "score"))
    parser.add_argument("--n", type=int, choices=SIZES)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    args = parser.parse_args()
    if args.cmd in ("train", "pose"):
        if not args.n:
            parser.error(f"{args.cmd} needs --n")
        {"train": cmd_train, "pose": cmd_pose}[args.cmd](args.n, args.seed)
    else:
        {"prepare": cmd_prepare, "bench": cmd_bench, "score": cmd_score}[args.cmd]()


if __name__ == "__main__":
    main()
