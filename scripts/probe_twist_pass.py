from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL, EFFORT, MAX_TOKENS = "google/gemini-helium", "medium", 32000
SIDE, HEADER, HOLD = 768, 56, 4
MARGIN_SECONDS, ROOM, SKIP_SECONDS = 0.2, 1.6, 1.0
BASE_COST, CENTRE_COST, ANCHOR_COST, JUMP_COST, SKIP_COST, SIZE_GAIN, MOTION_GAIN = 0.3, 1.0, 20.0, 4.0, 0.1, 0.3, 3.0
MOTION_WIDTH, MOTION_STEP = 640, 28
PROMPT = """This video shows one acrobatic move from a parkour competition, cropped on the athlete. It is a frame-by-frame replay: each second of the video holds one frame of the original footage, which was filmed at FPS frames per second, and the number in the top left corner is the frame number. A first reading of the full-speed clip found FLIPS.

Your only job is to count the twist: how many times the body turns about its own long axis, the line from head to feet, between take-off and landing, the way a gymnastics or parkour judge counts it. A half twist is 0.5, a full twist 1, a double 2, a triple 3. Somersault rotation, head over heels, is not twist: a plain flip has twist 0. A cork counts its twists the same way. Turns made on the ground or on the hands before the take-off (a round-off, a cartwheel, a turn in the run-up) do not count.

Work in this order and write each step down:
1. The frame number where the last contact ends and the flight begins, and the frame number of the landing.
2. For each frame of the flight, one short line: the frame number, how the body lies (upright, leaning, horizontal, inverted) and which side of the torso faces the camera (chest, back, left side, right side).
3. From that list, the twist to the nearest half. Check it against the way the chest faces at take-off and at landing.

End with one JSON object and nothing after it, with these keys: "takeoff_frame", "landing_frame", "twist", "twist_way" ("left", "right" or "none"), "confidence" ("high", "medium" or "low"), "note" (one sentence on what was hard to see)."""


def detections(frames: list[np.ndarray], weights: str) -> list[np.ndarray]:
    import torch
    from ultralytics import YOLO

    model = YOLO(weights)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return [model.predict(frame, classes=[0], conf=0.1, imgsz=1280, device=device, verbose=False)[0].boxes.xywh.cpu().numpy().reshape(-1, 4) for frame in frames]


def moving(frames: list[np.ndarray]) -> list[np.ndarray]:
    scale = MOTION_WIDTH / frames[0].shape[1]
    small = [cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY) for frame in frames]
    maps = []
    for before, now in zip(small, small[1:]):
        corners = cv2.goodFeaturesToTrack(before, 400, 0.01, 8)
        shift = None
        if corners is not None:
            landed, kept, _ = cv2.calcOpticalFlowPyrLK(before, now, corners, None)
            held = kept.ravel() == 1
            if held.sum() >= 6:
                shift, _ = cv2.estimateAffinePartial2D(corners[held], landed[held], method=cv2.RANSAC)
        if shift is None:
            shift = np.float32([[1, 0, 0], [0, 1, 0]])
        steadied = cv2.warpAffine(before, shift, (now.shape[1], now.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        maps.append(cv2.GaussianBlur(cv2.absdiff(now, steadied), (5, 5), 0) > MOTION_STEP)
    return [maps[0], *maps]


def motion_inside(boxes: np.ndarray, motion: np.ndarray, scale: float) -> np.ndarray:
    shares = []
    for x, y, w, h in boxes * scale:
        patch = motion[max(0, int(y - h / 2)) : int(y + h / 2) + 1, max(0, int(x - w / 2)) : int(x + w / 2) + 1]
        shares.append(patch.mean() if patch.size else 0.0)
    return np.array(shares)


def athlete_path(found: list[np.ndarray], motion: list[np.ndarray], width: int, max_skip: int, aim: np.ndarray, pull: float) -> np.ndarray:
    best: list[np.ndarray] = []
    back: list[np.ndarray] = []
    for now, boxes in enumerate(found):
        taller = np.clip(np.log2(boxes[:, 3] / np.median(boxes[:, 3])), -1, 3) if len(boxes) else np.zeros(0)
        own = BASE_COST + pull * np.linalg.norm(boxes[:, :2] - aim[now], axis=1) / width - SIZE_GAIN * taller - MOTION_GAIN * motion_inside(boxes, motion[now], MOTION_WIDTH / width)
        total, source = own + SKIP_COST * now, np.full((len(boxes), 2), -1)
        for skip in range(1, max_skip + 1):
            before = now - skip
            if before < 0 or not len(found[before]) or not len(boxes):
                continue
            jump = np.linalg.norm(boxes[:, None, :2] - found[before][None, :, :2], axis=2) / width
            reach = best[before][None, :] + JUMP_COST * jump + SKIP_COST * (skip - 1)
            pick = reach.argmin(axis=1)
            cost = own + reach[np.arange(len(boxes)), pick]
            better = cost < total
            total[better] = cost[better]
            source[better] = np.stack([np.full(len(boxes), before), pick], axis=1)[better]
        best.append(total)
        back.append(source)
    path = np.full((len(found), 4), np.nan)
    ends = [(best[frame].min() + SKIP_COST * (len(found) - 1 - frame), frame) for frame in range(len(found)) if len(best[frame])]
    if not ends:
        return path
    frame = min(ends)[1]
    box = int(best[frame].argmin())
    while frame >= 0:
        path[frame] = found[frame][box]
        frame, box = back[frame][box]
    return path


def filled(path: np.ndarray, aim: np.ndarray | None) -> np.ndarray:
    index = np.arange(len(path))
    known = ~np.isnan(path[:, 0])
    if not known.any() and aim is None:
        raise SystemExit("no person found")
    whole = np.zeros_like(path)
    if known.any():
        whole = np.stack([np.interp(index, index[known], path[known, column]) for column in range(4)], axis=1)
    if aim is not None:
        whole[~known, :2] = aim[~known]
    kernel = np.ones(5) / 5
    for column in (0, 1):
        padded = np.pad(whole[:, column], 2, mode="edge")
        whole[:, column] = np.convolve(padded, kernel, mode="valid")
    return whole


def crop_sides(boxes: np.ndarray, fps: float) -> np.ndarray:
    reach = max(2, round(0.4 * fps))
    size = np.pad(boxes[:, 2:].max(axis=1), reach, mode="edge")
    widest = np.array([size[step : step + 2 * reach + 1].max() for step in range(len(boxes))])
    smooth = np.convolve(np.pad(widest, reach, mode="edge"), np.ones(2 * reach + 1) / (2 * reach + 1), mode="valid")
    return np.maximum(240, ROOM * smooth).astype(int) // 2 * 2


def cut_out(frame: np.ndarray, x: float, y: float, side: int) -> np.ndarray:
    half = side // 2
    padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT)
    left, top = int(round(min(max(x, 0), frame.shape[1]))), int(round(min(max(y, 0), frame.shape[0])))
    return cv2.resize(padded[top : top + side, left : left + side], (SIDE, SIDE), interpolation=cv2.INTER_CUBIC)


def numbered(picture: np.ndarray, number: int) -> np.ndarray:
    strip = np.zeros((HEADER, SIDE, 3), np.uint8)
    cv2.putText(strip, str(number), (12, HEADER - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    return np.vstack([strip, picture])


def crop_clip(clip: dict, source: Path, out: Path, weights: str, anchors: list | None) -> dict:
    reader = cv2.VideoCapture(str(source))
    frames = []
    while True:
        read, frame = reader.read()
        if not read:
            break
        frames.append(frame)
    reader.release()
    fps = clip["fps"]
    first = max(0, round((clip["labelled"][0] - clip["cut"][0] - MARGIN_SECONDS) * fps))
    last = min(len(frames) - 1, round((clip["labelled"][1] - clip["cut"][0] + MARGIN_SECONDS) * fps))
    frames = frames[first : last + 1]
    height, width = frames[0].shape[:2]
    kept = out / f"{clip['id']}_boxes.json"
    if kept.is_file():
        found = [np.array(boxes).reshape(-1, 4) for boxes in json.loads(kept.read_text())]
    else:
        found = detections(frames, weights)
        kept.write_text(json.dumps([boxes.round(1).tolist() for boxes in found]))
    steps = np.arange(len(frames))
    marks = np.array(anchors or [], dtype=float).reshape(-1, 3)
    aim = np.stack([np.interp(steps, marks[:, 0] - 1, marks[:, column]) for column in (1, 2)], axis=1) if len(marks) else np.tile([width / 2, height / 2], (len(frames), 1))
    path = athlete_path(found, moving(frames), width, round(SKIP_SECONDS * fps), aim, ANCHOR_COST if len(marks) else CENTRE_COST)
    seen = int((~np.isnan(path[:, 0])).sum())
    boxes = filled(path, aim if len(marks) else None)
    sides = crop_sides(boxes, fps)
    pictures = [numbered(cut_out(frames[step], x, y, sides[step]), step + 1) for step, (x, y, _, _) in enumerate(boxes)]
    with tempfile.TemporaryDirectory() as folder:
        for step, picture in enumerate(pictures):
            cv2.imwrite(f"{folder}/{step:04d}.png", picture)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "1", "-i", f"{folder}/%04d.png", "-vf", f"fps={HOLD}", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out / f"{clip['id']}.mp4")], check=True)
    picks = np.linspace(0, len(pictures) - 1, 12).round().astype(int)
    sheet = np.vstack([np.hstack([cv2.resize(pictures[pick], (192, 204)) for pick in picks[row * 6 : row * 6 + 6]]) for row in range(2)])
    cv2.imwrite(str(out / f"{clip['id']}_sheet.jpg"), sheet)
    return {"first_frame": first, "frames": len(pictures), "fps": fps, "crop_side": [int(sides.min()), int(sides.max())], "frames_with_athlete_found": seen, "athlete_marked_by_hand": bool(len(marks))}


def cmd_crop(args: argparse.Namespace) -> None:
    manifest = json.loads((args.bench / "manifest.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    notes_file = args.out / "crops.json"
    notes = json.loads(notes_file.read_text()) if notes_file.is_file() else {}
    anchors = json.loads(args.anchors.read_text()) if args.anchors else {}
    for clip in manifest["clips"]:
        if args.only and clip["id"] not in args.only:
            continue
        notes[clip["id"]] = crop_clip(clip, args.clips / f"{clip['id']}.mp4", args.out, args.weights, anchors.get(clip['id']))
        notes_file.write_text(json.dumps(notes, indent=1) + "\n")
        print(clip["id"], notes[clip["id"]], flush=True)


def flips_said(first: dict) -> str:
    count = float(first.get("flip") or 0)
    if count == 0:
        return "no somersault"
    way = first.get("direction") or "unknown direction"
    return f"{count:g} somersault{'s' if count > 1 else ''}, going {way}"


def asked(video: Path, prompt: str, key: str) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(video.read_bytes()).decode()}}]}],
        "reasoning": {"effort": EFFORT},
        "max_tokens": MAX_TOKENS,
        "provider": {"data_collection": "deny", "allow_fallbacks": False},
        "usage": {"include": True},
    }
    request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def last_object(text: str) -> dict | None:
    for start in reversed([found.start() for found in re.finditer(r"\{", text)]):
        try:
            return json.loads(text[start : text.rindex("}") + 1])
        except ValueError:
            continue
    return None


def cmd_ask(args: argparse.Namespace) -> None:
    key = os.environ["OPENROUTER_API_KEY"]
    manifest = json.loads((args.bench / "manifest.json").read_text())
    first_pass = json.loads((args.bench / "results" / args.first / "answers.json").read_text())
    crops = json.loads((args.crops / "crops.json").read_text())
    spent_file = args.out / "spent.json"
    args.out.mkdir(parents=True, exist_ok=True)
    spent = json.loads(spent_file.read_text())["usd"] if spent_file.is_file() else 0.0
    for clip in manifest["clips"]:
        name = clip["id"]
        folder = args.out / name
        if (args.only and name not in args.only) or (folder / "raw.json").is_file():
            continue
        if spent >= args.cap:
            sys.exit(f"spend cap reached at {spent:.2f} dollars")
        folder.mkdir(parents=True, exist_ok=True)
        prompt = PROMPT.replace("FPS", str(crops[name]["fps"])).replace("FLIPS", flips_said(first_pass[name]))
        started = time.time()
        try:
            reply = asked(args.crops / f"{name}.mp4", prompt, key)
        except Exception as error:
            print(name, "FAILED", type(error).__name__, str(error)[:200], flush=True)
            continue
        usage = reply.get("usage") or {}
        spent += float(usage.get("cost") or 0)
        spent_file.write_text(json.dumps({"usd": round(spent, 4)}))
        text = ((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        (folder / "raw.json").write_text(json.dumps({"model": reply.get("model"), "provider": reply.get("provider"), "usage": usage, "prompt": prompt, "text": text}, indent=1))
        answer = last_object(text)
        if answer is None:
            print(name, "FAILED", f"no JSON in reply, {usage.get('completion_tokens')} output tokens", f"(total ${spent:.2f})", flush=True)
            continue
        (folder / "answer.json").write_text(json.dumps(answer, indent=1, ensure_ascii=False))
        print(name, round(time.time() - started), "s", usage.get("prompt_tokens"), "+", usage.get("completion_tokens"), "tokens", f"${float(usage.get('cost') or 0):.3f}", f"(total ${spent:.2f})", flush=True)


def cmd_merge(args: argparse.Namespace) -> None:
    first_pass = json.loads((args.bench / "results" / args.first / "answers.json").read_text())
    merged = {}
    for name, answer in first_pass.items():
        second = args.runs / name / "answer.json"
        if not second.is_file():
            continue
        twist = json.loads(second.read_text())
        merged[name] = {**answer, "twist": twist.get("twist"), "twist_first_pass": answer.get("twist"), "twist_pass": twist}
    out = args.bench / "results" / args.strategy
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers.json").write_text(json.dumps(merged, indent=1, ensure_ascii=False) + "\n")
    print(len(merged), "clips merged into", out)


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    crop = commands.add_parser("crop")
    crop.add_argument("--bench", type=Path, required=True)
    crop.add_argument("--clips", type=Path, required=True)
    crop.add_argument("--out", type=Path, required=True)
    crop.add_argument("--weights", default="yolo11m.pt")
    crop.add_argument("--anchors", type=Path)
    crop.add_argument("--only", nargs="*")
    crop.set_defaults(run=cmd_crop)
    ask = commands.add_parser("ask")
    ask.add_argument("--bench", type=Path, required=True)
    ask.add_argument("--crops", type=Path, required=True)
    ask.add_argument("--out", type=Path, required=True)
    ask.add_argument("--first", default="gemini-helium_video")
    ask.add_argument("--cap", type=float, required=True)
    ask.add_argument("--only", nargs="*")
    ask.set_defaults(run=cmd_ask)
    merge = commands.add_parser("merge")
    merge.add_argument("--bench", type=Path, required=True)
    merge.add_argument("--runs", type=Path, required=True)
    merge.add_argument("--first", default="gemini-helium_video")
    merge.add_argument("--strategy", required=True)
    merge.set_defaults(run=cmd_merge)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
