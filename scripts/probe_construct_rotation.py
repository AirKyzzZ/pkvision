from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

TURN = 2 * np.pi
STEP, MIN_FLIP = 0.5, 0.4
EDGES, MARGIN_SECONDS, MIN_REFERENCE = (0.05, 0.95), 0.1, 0.2
JOINTS = ("Hips", "Neck", "Thigh.L", "Thigh.R", "UpperArm.L", "UpperArm.R", "Shin.L", "Shin.R", "Foot.L", "Foot.R")
MIN_BEND = np.radians(15)
SIZES = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}
ATTRIBUTES = ("flip", "twist", "direction")


def unit(vectors: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(length > 1e-12, length, 1.0)


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", a, b)


def read_glb(path: Path) -> tuple[dict, bytes]:
    raw = Path(path).read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + size]), raw[28 + size :]


def accessor(doc: dict, blob: bytes, index: int) -> np.ndarray:
    spec = doc["accessors"][index]
    view = doc["bufferViews"][spec["bufferView"]]
    width = SIZES[spec["type"]]
    if spec["componentType"] != 5126 or view.get("byteStride", 4 * width) != 4 * width:
        raise ValueError(f"accessor {index} is not packed float32")
    start = view.get("byteOffset", 0) + spec.get("byteOffset", 0)
    return np.frombuffer(blob, dtype="<f4", count=spec["count"] * width, offset=start).reshape(spec["count"], width).astype(float)


def rotation(quaternions: np.ndarray) -> np.ndarray:
    x, y, z, w = unit(quaternions).T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def sampled(times: np.ndarray, values: np.ndarray, grid: np.ndarray, mode: str) -> np.ndarray:
    if mode == "CUBICSPLINE":
        values = values.reshape(len(times), 3, -1)[:, 1]
    before = np.clip(np.searchsorted(times, grid, side="right") - 1, 0, len(times) - 1)
    if mode == "STEP" or len(times) == 1:
        return values[before]
    after = np.clip(before + 1, 0, len(times) - 1)
    span = np.where(times[after] > times[before], times[after] - times[before], 1.0)
    weight = np.clip((grid - times[before]) / span, 0.0, 1.0)[:, None]
    ahead = values[after]
    if values.shape[1] == 4:
        ahead = np.where(dot(values[before], ahead)[:, None] < 0, -ahead, ahead)
    return values[before] * (1 - weight) + ahead * weight


def performer_animations(doc: dict) -> list[int]:
    joints = set(doc["skins"][0]["joints"])
    found = []
    for index, animation in enumerate(doc.get("animations", [])):
        for channel in animation["channels"]:
            keys = doc["accessors"][animation["samplers"][channel["sampler"]]["input"]]["count"]
            if channel["target"].get("node") in joints and channel["target"]["path"] == "rotation" and keys > 2:
                found.append(index)
                break
    return found


def positions(doc: dict, blob: bytes, animation: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    nodes = doc["nodes"]
    channels = {}
    grid = np.zeros(1)
    for channel in doc["animations"][animation]["channels"]:
        sampler = doc["animations"][animation]["samplers"][channel["sampler"]]
        times = accessor(doc, blob, sampler["input"])[:, 0]
        channels[(channel["target"]["node"], channel["target"]["path"])] = (times, sampler)
        grid = times if len(times) > len(grid) else grid
    parents = {child: index for index, node in enumerate(nodes) for child in node.get("children", [])}
    frames = len(grid)
    world: dict[int, np.ndarray] = {}

    def moved(index: int, path: str, rest: list[float]) -> np.ndarray:
        if (index, path) not in channels:
            return np.tile(np.asarray(nodes[index].get(path, rest), dtype=float), (frames, 1))
        times, sampler = channels[(index, path)]
        return sampled(times, accessor(doc, blob, sampler["output"]), grid, sampler.get("interpolation", "LINEAR"))

    def local(index: int) -> np.ndarray:
        matrix = np.tile(np.eye(4), (frames, 1, 1))
        if "matrix" in nodes[index]:
            return matrix @ np.asarray(nodes[index]["matrix"], dtype=float).reshape(4, 4).T
        matrix[:, :3, :3] = rotation(moved(index, "rotation", [0, 0, 0, 1])) * moved(index, "scale", [1, 1, 1])[:, None, :]
        matrix[:, :3, 3] = moved(index, "translation", [0, 0, 0])
        return matrix

    def placed(index: int) -> np.ndarray:
        if index not in world:
            world[index] = placed(parents[index]) @ local(index) if index in parents else local(index)
        return world[index]

    named = {nodes[joint]["name"]: joint for joint in doc["skins"][0]["joints"]}
    return grid, {name: placed(named[name])[:, :3, 3] for name in JOINTS}


def body(points: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    long = unit(points["Neck"] - points["Hips"])
    across = (points["Thigh.R"] - points["Thigh.L"]) + (points["UpperArm.R"] - points["UpperArm.L"])
    side = unit(across - dot(across, long)[:, None] * long)
    return long, side, np.cross(long, side)


def knees_forward(points: dict[str, np.ndarray], side: np.ndarray) -> float | None:
    votes = []
    for leg in ("L", "R"):
        thigh = unit(points[f"Shin.{leg}"] - points[f"Thigh.{leg}"])
        shin = unit(points[f"Foot.{leg}"] - points[f"Shin.{leg}"])
        fold = np.cross(thigh, shin)
        bent = np.linalg.norm(fold, axis=1) > np.sin(MIN_BEND)
        votes.extend(dot(fold[bent], side[bent]) < 0)
    return round(float(np.mean(votes)), 3) if votes else None


def somersault(long: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    swept = np.cross(long[:-1], long[1:])
    size = np.linalg.norm(swept, axis=1)
    steps = unit(swept) * np.arctan2(size, dot(long[:-1], long[1:]))[:, None]
    axis = unit(steps.sum(0))
    plain = np.concatenate([[0.0], np.cumsum(steps @ axis)]) / TURN
    flat = long - (long @ axis)[:, None] * axis
    kept = np.flatnonzero(np.linalg.norm(flat, axis=1) > MIN_REFERENCE)
    if abs(plain[-1]) < MIN_FLIP or not len(kept):
        return axis, plain
    first = unit(flat[kept[0]])
    angle = np.arctan2(flat[kept] @ np.cross(axis, first), flat[kept] @ first)
    turns = np.interp(np.arange(len(long)), kept, np.unwrap(angle)) / TURN
    return axis, turns - turns[0]


def twist_about(long: np.ndarray, side: np.ndarray, axis: np.ndarray) -> np.ndarray:
    reference = axis - dot(long, axis)[:, None] * long
    seen = np.linalg.norm(reference, axis=1) > MIN_REFERENCE
    reference = unit(reference)
    angle = np.arctan2(dot(np.cross(reference, side), long), dot(reference, side))
    if not seen.any():
        return np.zeros(len(long))
    kept = np.flatnonzero(seen)
    return np.interp(np.arange(len(long)), kept, np.unwrap(angle[kept])) / TURN


def twist_carried(long: np.ndarray, side: np.ndarray) -> np.ndarray:
    swept = np.cross(long[:-1], long[1:])
    lean = np.arctan2(np.linalg.norm(swept, axis=1), dot(long[:-1], long[1:]))
    pivot = unit(swept)
    carried = (
        side[:-1] * np.cos(lean)[:, None]
        + np.cross(pivot, side[:-1]) * np.sin(lean)[:, None]
        + pivot * (dot(pivot, side[:-1]) * (1 - np.cos(lean)))[:, None]
    )
    steps = np.arctan2(dot(np.cross(carried, side[1:]), long[1:]), dot(carried, side[1:]))
    return np.concatenate([[0.0], np.cumsum(steps)]) / TURN


def window(progress: np.ndarray) -> tuple[int, int]:
    net = progress[-1]
    below = np.flatnonzero(progress <= EDGES[0] * net)
    start = int(below[-1]) if len(below) else 0
    above = np.flatnonzero(progress[start:] >= EDGES[1] * net)
    return start, start + int(above[0]) if len(above) else len(progress) - 1


def rounded(value: float) -> float:
    return float(round(abs(value) / STEP) * STEP)


def counted(points: dict[str, np.ndarray], fps: float) -> dict:
    long, side, front = body(points)
    axis, turns = somersault(long)
    carried = twist_carried(long, side)
    flips = turns[-1]
    result = {
        "flip_raw": round(float(abs(flips)), 3),
        "flip": rounded(flips),
        "twist_carried_clip": round(float(abs(carried[-1])), 3),
        "knees_bend_forward": knees_forward(points, side),
    }
    if abs(flips) < MIN_FLIP:
        twist = carried[-1]
        return {**result, "twist_raw": round(float(abs(twist)), 3), "twist": rounded(twist), "direction": "none", "window": None}
    progress = turns * np.sign(flips)
    start, end = window(progress)
    margin = int(round(MARGIN_SECONDS * fps))
    first, last = max(0, start - margin), min(len(turns) - 1, end + margin)
    about = twist_about(long, side, axis)
    twist = about[last] - about[first]
    lateral, sagittal = float(axis @ side[start]), float(axis @ front[start])
    direction = "side" if abs(sagittal) > abs(lateral) else ("backward" if lateral > 0 else "forward")
    return {
        **result,
        "twist_raw": round(float(abs(twist)), 3),
        "twist": rounded(twist),
        "twist_clip": round(float(abs(about[-1] - about[0])), 3),
        "direction": direction,
        "window": [first + 1, last + 1],
        "takeoff_frame": start + 1,
        "axis_from_horizontal_deg": round(float(np.degrees(np.arcsin(min(1.0, abs(axis[1]))))), 1),
    }


def cmd_count(root: Path, out: Path) -> None:
    index = json.loads((root / "snapshot.json").read_text())
    rows = []
    for clip in index["clips"]:
        doc, blob = read_glb(root / "scenes" / clip["uid"] / "scene.glb")
        for order, animation in enumerate(performer_animations(doc)):
            _, points = positions(doc, blob, animation)
            rows.append(
                {
                    "name": clip["name"],
                    "scene": clip["uid"][:8],
                    "made_by": clip["model"],
                    "variant": clip.get("versionLabel") or "Original",
                    "frames": clip["numFrames"],
                    "fps": clip["fps"],
                    "animation": order + 1,
                    **counted(points, float(clip["fps"])),
                }
            )
    out.write_text(json.dumps({"source": "construct.parkourtheory.com", "generated_at": index["generatedAt"], "scenes": rows}, indent=1) + "\n")
    for row in rows:
        print(f"{row['name'][:44]:44} {row['made_by'][:8]:8} a{row['animation']} flip {row['flip']:<4} twist {row['twist']:<4} {row['direction']}")


def scores(rows: list[dict], truth: dict[str, dict]) -> dict:
    kept = [row for row in rows if row["animation"] == 1 and row["name"] in truth and row.get("variant", "Original") == "Original"]
    lines = []
    for row in kept:
        want = truth[row["name"]]
        lines.append({"name": row["name"], "scene": row["scene"], "made_by": row["made_by"], **{f"{a}_ok": row[a] == want[a] for a in ATTRIBUTES}})
    groups = {"all": lines, "hand_made": [l for l in lines if l["made_by"] == "uploaded-blend"], "agent": [l for l in lines if l["made_by"] != "uploaded-blend"]}
    summary = {}
    for label, group in groups.items():
        summary[label] = {"scenes": len(group), **{a: sum(l[f"{a}_ok"] for l in group) for a in ATTRIBUTES}}
        summary[label]["flip_and_twist"] = sum(l["flip_ok"] and l["twist_ok"] for l in group)
    return {"summary": summary, "scenes": lines}


def cmd_score(counts: Path, truth: Path, out: Path) -> None:
    report = scores(json.loads(counts.read_text())["scenes"], json.loads(truth.read_text())["moves"])
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["summary"], indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("count", "score"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--counts", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "count":
        cmd_count(args.root, args.out)
    else:
        cmd_score(args.counts, args.truth, args.out)


if __name__ == "__main__":
    main()
