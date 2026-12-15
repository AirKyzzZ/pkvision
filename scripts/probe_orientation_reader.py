from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FRAMES, COLUMNS, TILE, CROP = 24, 6, 320, 384
STRIP_COLUMNS, STRIP_SHEET, STRIP_LIMIT = 4, 8, 48
FACINGS = ("chest", "chest_left", "left", "back_left", "back", "back_right", "right", "chest_right")
TILTS = {"flat": 0.0, "head_toward": 40.0, "head_at_camera": 80.0, "head_away": -40.0, "feet_at_camera": -80.0}
CAMERA = np.array([0.0, 0.0, 1.0])
HALF_TURN_DEG, TAKEOFF_TWIST_DEG = 179.0, 45.0
LEFT, RIGHT, SPINE, CHEST = (0, 140, 255), (255, 200, 80), (235, 235, 235), (0, 230, 255)
BONES = (
    ((0.0, 0.0, 0.0), (0.0, 0.55, 0.0), SPINE), ((0.0, 0.55, 0.0), (0.0, 0.8, 0.0), SPINE),
    ((0.0, 0.0, 0.0), (0.18, 0.0, 0.0), LEFT), ((0.18, 0.0, 0.0), (0.2, -0.85, 0.0), LEFT),
    ((0.0, 0.55, 0.0), (0.24, 0.55, 0.0), LEFT), ((0.24, 0.55, 0.0), (0.32, 0.1, 0.0), LEFT),
    ((0.0, 0.0, 0.0), (-0.18, 0.0, 0.0), RIGHT), ((-0.18, 0.0, 0.0), (-0.2, -0.85, 0.0), RIGHT),
    ((0.0, 0.55, 0.0), (-0.24, 0.55, 0.0), RIGHT), ((-0.24, 0.55, 0.0), (-0.32, 0.1, 0.0), RIGHT),
    ((0.0, 0.35, 0.0), (0.0, 0.35, 0.3), CHEST), ((0.0, 0.8, 0.0), (0.0, 0.8, 0.2), CHEST),
)


def body_frame(clock: float, facing: str, tilt: str) -> np.ndarray:
    along, lean = np.radians(90.0 - 30.0 * clock), np.radians(TILTS[tilt])
    spine = np.array([np.cos(lean) * np.cos(along), np.cos(lean) * np.sin(along), np.sin(lean)])
    toward = CAMERA - spine * (CAMERA @ spine)
    toward /= np.linalg.norm(toward)
    turn = np.radians(-45.0 * FACINGS.index(facing))
    chest = toward * np.cos(turn) + np.cross(spine, toward) * np.sin(turn)
    return np.stack([np.cross(spine, chest), spine, chest], axis=1)


def rotation_vector(step: np.ndarray, previous: np.ndarray) -> np.ndarray:
    angle = np.degrees(np.arccos(np.clip((np.trace(step) - 1) / 2, -1.0, 1.0)))
    if angle > HALF_TURN_DEG:
        axis = np.sqrt(np.clip((np.diag(step) + 1) / 2, 0.0, 1.0))
        signs = np.sign([1.0, step[0, 1], step[0, 2]]) if axis[0] > 0.5 else np.sign([step[0, 1], 1.0, step[1, 2]]) if axis[1] > 0.5 else np.sign([step[0, 2], step[1, 2], 1.0])
        axis = axis * np.where(signs == 0, 1.0, signs)
        return angle * axis * (-1.0 if previous @ axis < 0 else 1.0)
    axis = np.array([step[2, 1] - step[1, 2], step[0, 2] - step[2, 0], step[1, 0] - step[0, 1]])
    return angle * axis / np.linalg.norm(axis) if np.linalg.norm(axis) > 1e-9 else np.zeros(3)


def counts(frames: list[dict | None]) -> dict:
    seen = [body_frame(f["clock"], f["facing"], f["tilt"]) for f in frames if f]
    spines = [frame[:, 1] for frame in seen]
    swings = [np.cross(before, after) for before, after in zip(spines, spines[1:])]
    axis = np.sum(swings, axis=0) if swings else np.zeros(3)
    somersault = 0.0
    if np.linalg.norm(axis) > 1e-6:
        axis = axis / np.linalg.norm(axis)
        somersault = float(sum(np.degrees(np.arctan2(swing @ axis, before @ after)) for swing, before, after in zip(swings, spines, spines[1:])))
    twist, takeoff, last = 0.0, np.zeros(3), np.zeros(3)
    for before, after in zip(seen, seen[1:]):
        last = rotation_vector(before.T @ after, last)
        if abs(twist) < TAKEOFF_TWIST_DEG:
            takeoff += last
        twist += float(last[1])
    direction = "none" if abs(somersault) < 90 else "side" if abs(takeoff[2]) > abs(takeoff[0]) else "forward" if takeoff[0] > 0 else "backward"
    return {"flip": round(abs(somersault) / 180) / 2, "twist": round(abs(twist) / 180) / 2, "direction": direction,
            "degrees": {"somersault": round(abs(somersault), 1), "twist": round(twist, 1)},
            "frames_read": len(seen), "frames": len(frames)}


def sampled(first: int, last: int) -> list[int]:
    return [int(i) for i in np.linspace(first, last, FRAMES).round()]


def consecutive(first: int, last: int) -> list[int]:
    step = max(1, -(-(last - first + 1) // STRIP_LIMIT))
    return list(range(first, last + 1, step))


def frames_of(video: Path, wanted: list[int]) -> list[np.ndarray]:
    import cv2

    capture, kept, index = cv2.VideoCapture(str(video)), {}, 0
    while index <= max(wanted):
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted:
            kept[index] = frame
        index += 1
    missing = [i for i in wanted if i not in kept]
    if missing:
        raise RuntimeError(f"{video.name}: frames {missing} could not be read")
    return [kept[i] for i in wanted]


def frame_count(video: Path) -> tuple[int, float]:
    import cv2

    capture, total = cv2.VideoCapture(str(video)), 0
    while capture.grab():
        total += 1
    return total, float(capture.get(cv2.CAP_PROP_FPS))


def fitted(image: np.ndarray, side: int) -> np.ndarray:
    import cv2

    scale = side / max(image.shape[:2])
    return cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def tile(image: np.ndarray, label: str, ruled: bool, side: int = TILE) -> np.ndarray:
    import cv2

    small = fitted(image, side)
    height, width = small.shape[:2]
    if ruled:
        for share in (25, 50, 75):
            x, y = width * share // 100, height * share // 100
            cv2.line(small, (x, 0), (x, height), (255, 255, 255), 1)
            cv2.line(small, (0, y), (width, y), (255, 255, 255), 1)
            cv2.putText(small, str(share), (x + 2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
            cv2.putText(small, str(share), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
    canvas = np.zeros((side + 22, side, 3), np.uint8)
    canvas[22:22 + height, (side - width) // 2:(side - width) // 2 + width] = small
    cv2.putText(canvas, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return canvas


def sheet(tiles: list[np.ndarray], columns: int = COLUMNS) -> np.ndarray:
    padded = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    rows = [np.hstack(padded[i:i + columns]) for i in range(0, len(padded), columns)]
    return np.vstack(rows)


def mannequin(frame: np.ndarray, side: int) -> np.ndarray:
    import cv2

    canvas = np.full((side, side, 3), 40, np.uint8)
    placed = lambda point: frame @ np.array(point)
    bones = sorted(BONES, key=lambda bone: placed(bone[0])[2] + placed(bone[1])[2])
    pixel = lambda p: (round(side / 2 + p[0] * side * 0.42), round(side / 2 - p[1] * side * 0.42))
    for start, end, colour in bones:
        a, b = placed(start), placed(end)
        near = (a[2] + b[2]) / 2 > 0
        cv2.line(canvas, pixel(a), pixel(b), colour if near else tuple(int(c * 0.5) for c in colour), 7 if near else 4, cv2.LINE_AA)
    head = placed((0.0, 0.8, 0.0))
    cv2.circle(canvas, pixel(head), round(side * 0.05), SPINE, 2, cv2.LINE_AA)
    cv2.putText(canvas, "orange = athlete's left, blue = right, yellow = chest and nose", (6, side - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 200, 200), 1)
    return canvas


def cmd_overview(video: Path, out: Path) -> None:
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    total, fps = frame_count(video)
    wanted = sampled(0, total - 1)
    tiles = [tile(image, f"frame {i}", True) for i, image in zip(wanted, frames_of(video, wanted))]
    cv2.imwrite(str(out / "overview.jpg"), sheet(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps({"frames": total, "fps": round(fps, 2), "shown": wanted}))


def cmd_crops(video: Path, out: Path, first: int, last: int, box: list[float]) -> None:
    import cv2

    wanted = sampled(first, last)
    out.mkdir(parents=True, exist_ok=True)
    for n, image in enumerate(frames_of(video, wanted)):
        height, width = image.shape[:2]
        x0, y0, x1, y1 = (round(box[0] * width / 100), round(box[1] * height / 100), round(box[2] * width / 100), round(box[3] * height / 100))
        cv2.imwrite(str(out / f"crop_{n:02d}.jpg"), fitted(image[max(y0, 0):y1, max(x0, 0):x1], CROP), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "crops.json").write_text(json.dumps({"first": first, "last": last, "box": box, "source_frames": wanted}))
    print(json.dumps({"crops": len(wanted), "source_frames": wanted}))


def cmd_strip(video: Path, out: Path, first: int, last: int, box: list[float]) -> None:
    import cv2

    wanted = consecutive(first, last)
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for index, image in zip(wanted, frames_of(video, wanted)):
        height, width = image.shape[:2]
        x0, y0, x1, y1 = (round(box[0] * width / 100), round(box[1] * height / 100), round(box[2] * width / 100), round(box[3] * height / 100))
        tiles.append(tile(image[max(y0, 0):y1, max(x0, 0):x1], f"frame {index}", False, CROP))
    sheets = [tiles[i:i + STRIP_SHEET] for i in range(0, len(tiles), STRIP_SHEET)]
    for n, group in enumerate(sheets):
        cv2.imwrite(str(out / f"strip_{n:02d}.jpg"), sheet(group, STRIP_COLUMNS), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "strip.json").write_text(json.dumps({"first": first, "last": last, "box": box, "source_frames": wanted}))
    print(json.dumps({"sheets": len(sheets), "frames_per_sheet": STRIP_SHEET, "source_frames": wanted}))


def cmd_check(out: Path) -> None:
    import cv2

    reading = json.loads((out / "reading.json").read_text())["frames"]
    if len(reading) != FRAMES:
        raise SystemExit(f"reading.json must hold {FRAMES} entries, found {len(reading)}")
    for n, entry in enumerate(reading):
        crop = cv2.imread(str(out / f"crop_{n:02d}.jpg"))
        side = crop.shape[0]
        right = mannequin(body_frame(entry["clock"], entry["facing"], entry["tilt"]), side) if entry else np.full((side, side, 3), 40, np.uint8)
        cv2.imwrite(str(out / f"check_{n:02d}.jpg"), np.hstack([crop, right]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps({"checks": FRAMES, "read": sum(1 for entry in reading if entry)}))


def cmd_count(out: Path) -> None:
    print(json.dumps(counts(json.loads((out / "reading.json").read_text())["frames"])))


def main() -> None:
    parser = argparse.ArgumentParser(description="Tools for a reader that describes the torso orientation frame by frame; the counts come from code.")
    parser.add_argument("cmd", choices=("overview", "crops", "strip", "check", "count"))
    parser.add_argument("--video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int)
    parser.add_argument("--last", type=int)
    parser.add_argument("--box", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    args = parser.parse_args()
    if args.cmd == "overview":
        cmd_overview(args.video, args.out)
    elif args.cmd == "crops":
        cmd_crops(args.video, args.out, args.first, args.last, args.box)
    elif args.cmd == "strip":
        cmd_strip(args.video, args.out, args.first, args.last, args.box)
    elif args.cmd == "check":
        cmd_check(args.out)
    else:
        cmd_count(args.out)


if __name__ == "__main__":
    main()
