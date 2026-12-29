import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
WORK = Path.home() / "pkvision-work"
sys.path[:0] = [str(WORK / "invented"), str(WORK / "paper_v4"), str(WORK / "pkvision/scripts")]
import probe_construct_rotation as probe  # noqa: E402
from counter2 import count_rotation  # noqa: E402
from make import ALL, pose, rot  # noqa: E402

SCENES = Path.home() / "pkvision-data/construct_2026-12-18"
OUT = Path(__file__).resolve().parents[1] / "figures/fig_rotation_body.tex"
LEFT, UP, FRONT = np.eye(3)
J = {name: i for i, name in enumerate(ALL)}
LIMBS = (("UpperArm", "Forearm"), ("Forearm", "Hand"), ("Thigh", "Shin"), ("Shin", "Foot"))


def camera(yaw, pitch):
    return rot(LEFT, np.radians(pitch))[0] @ rot(UP, np.radians(yaw))[0]


def turned(shape, *turns, middle=0.5):
    points = shape - shape[J["Hips"]] - shape[J["Neck"]] * middle
    for axis, degrees in turns:
        points = points @ rot(axis, np.radians(degrees))[0].T
    return points


def drawing(points, view, scale, at=(0.0, 0.0)):
    seen = points @ view.T
    flat = seen[:, :2] * scale + np.asarray(at)
    xy = lambda p: f"({p[0]:.3f},{p[1]:.3f})"
    parts = []
    for side, style in (("L", "rotleft"), ("R", "rotright")):
        for a, b in LIMBS:
            i, j = J[f"{a}.{side}"], J[f"{b}.{side}"]
            parts.append((seen[[i, j], 2].mean(), rf"\draw[{style}] {xy(flat[i])} -- {xy(flat[j])};"))
    corners = [J[k] for k in ("UpperArm.L", "UpperArm.R", "Thigh.R", "Thigh.L")]
    across = seen[corners[0]] - seen[corners[1]]
    normal = np.cross(across, seen[J["Neck"]] - seen[J["Hips"]])
    style = "rotchest" if normal[2] / np.linalg.norm(normal) > 0.05 else "rotback"
    parts.append((seen[corners, 2].mean(), rf"\filldraw[{style}] " + " -- ".join(xy(flat[k]) for k in corners) + " -- cycle;"))
    parts.append((seen[J["Head"], 2] - 0.01, rf"\draw[rotneck] {xy(flat[J['Neck']])} -- {xy(flat[J['Head']])};"))
    head, face = flat[J["Head"]], flat[J["Face"]]
    nose = head + (face - head) * 1.35
    parts.append((seen[J["Head"], 2], rf"\draw[rotnose] {xy(head)} -- {xy(nose)}; \filldraw[rothead] {xy(head)} circle ({0.105 * scale:.3f});"))
    return "%\n".join(text for _, text in sorted(parts, key=lambda p: p[0]))


def path(points, view, scale):
    flat = (points @ view.T)[:, :2] * scale
    return " -- ".join(f"({x:.3f},{y:.3f})" for x, y in flat)


def ring(axis, centre, radius, start, stop, zero, count=40):
    zero = zero - (zero @ axis) * axis
    zero = zero / np.linalg.norm(zero)
    angles = np.radians(np.linspace(start, stop, count))[:, None]
    return centre + radius * (np.cos(angles) * zero + np.sin(angles) * np.cross(axis, zero))


def strips():
    view, macros = camera(90, 0), {}
    loose = pose(0.12, "wrap")
    tuck = pose(0.45, "tuck")
    for k in range(7):
        angle = 60 * k
        macros[f"flip{k}"] = drawing(turned(tuck if 0 < k < 6 else loose, (-LEFT, angle), middle=0.1), view, 0.6)
        macros[f"twist{k}"] = drawing(turned(loose, (UP, angle), middle=0.1), view, 0.6)
        tilt = 25 if 0 < k < 6 else 0
        macros[f"cork{k}"] = drawing(turned(loose, (UP, angle), (FRONT, tilt), (-LEFT, angle), middle=0.1), view, 0.6)
    return macros


def angles():
    view, scale = camera(38, 14), 1.1
    h, tilt = -LEFT, np.radians(28)
    long = np.cos(tilt) * UP + np.sin(tilt) * h
    side = np.cos(tilt) * h - np.sin(tilt) * UP
    body = turned(pose(0.12, "wrap"), (FRONT, 28))
    zero = np.zeros(3)
    leaning = lambda a, radius: radius * (np.cos(a) * UP + np.sin(a) * h)
    return {
        "anglephi": path(ring(h, zero, 1.26, 66, 66, UP, 1), view, scale),
        "angletheta": path(leaning(tilt * 0.45, 0.76)[None], view, scale),
        "anglepsi": path(ring(long, 1.36 * long, 0.46, 290, 290, -view[2], 1), view, scale),
        "anglebody": drawing(body, view, scale),
        "angledisc": path(ring(h, zero, 1.0, 0, 360, UP, 80), view, scale) + " -- cycle",
        "angleflip": path(ring(h, zero, 1.0, 35, 105, UP), view, scale),
        "angleplane": path(np.stack([zero, 1.0 * UP]), view, scale),
        "anglelong": path(np.stack([zero, 1.62 * long]), view, scale),
        "angleside": path(np.stack([zero, 0.80 * side]), view, scale),
        "angleaxis": path(np.stack([-0.6 * h, 1.45 * h]), view, scale),
        "angletilt": path(np.stack([leaning(a, 0.92) for a in np.linspace(0, tilt, 20)]), view, scale),
        "angletwist": path(ring(long, 1.36 * long, 0.24, 40, 330, -view[2]), view, scale),
    }


def tucked(tilt):
    view, scale, h = camera(66, 10), 1.45, FRONT
    shape = pose(0.92, "tuck")
    trunk = shape[J["Neck"]] - shape[J["Hips"]]
    lean = np.degrees(np.arctan2(trunk @ FRONT, trunk @ UP))
    body = turned(shape, (LEFT, tilt - lean), middle=0.0)
    hips = body[J["Hips"]]
    long = (body[J["Neck"]] - hips) / np.linalg.norm(body[J["Neck"]] - hips)
    tip = hips + 1.12 * long
    along = hips + (tip - hips) @ h * h
    middle = np.radians(tilt * 0.45)
    return {
        "tucktheta": path((hips + 0.86 * (np.cos(middle) * UP + np.sin(middle) * h))[None], view, scale),
        "tuckbody": drawing(body, view, scale),
        "tuckaxis": path(np.stack([hips - 0.62 * h, hips + 1.62 * h]), view, scale),
        "tucklong": path(np.stack([hips, tip]), view, scale),
        "tuckcone": path(ring(h, along, np.linalg.norm(tip - along), 0, 360, UP, 80), view, scale) + " -- cycle",
        "tuckturn": path(ring(h, along, np.linalg.norm(tip - along), 25, 115, UP), view, scale),
        "tuckplane": path(np.stack([hips, hips + 0.95 * UP]), view, scale),
        "tucktilt": path(hips + 0.72 * np.stack([np.cos(a) * UP + np.sin(a) * h for a in np.linspace(0, np.radians(tilt), 20)]), view, scale),
        "tuckedge": path(np.stack([hips, ring(h, along, np.linalg.norm(tip - along), 180, 180, UP, 1)[0]]), view, scale),
    }


def scene_counts():
    index = json.loads((SCENES / "snapshot.json").read_text())
    clip = next(c for c in index["clips"] if c["name"] == "Triple Side Flip")
    doc, blob = probe.read_glb(SCENES / "scenes" / clip["uid"] / "scene.glb")
    _, points = probe.positions(doc, blob, probe.performer_animations(doc)[0])
    old, new = probe.counted(points, float(clip["fps"])), count_rotation(points)
    return {"oldF": old["flip_raw"], "oldT": old["twist_raw"], "newF": abs(new["flips_raw"]), "newT": abs(new["twists_raw"])}


if __name__ == "__main__":
    counts = {k: f"{v:.2f}" for k, v in scene_counts().items()}
    print(counts)
    macros = {**strips(), **angles(), **tucked(59), **counts}
    OUT.write_text("".join(f"\\expandafter\\def\\csname pkrot{k}\\endcsname{{%\n{v}}}\n" for k, v in macros.items()))
