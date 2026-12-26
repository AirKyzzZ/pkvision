import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
WORK = Path.home() / "pkvision-work"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(WORK / "night")]
from count_nlf_registered import SMPL, choose, count, smooth  # noqa: E402
from fig_rotation import camera, drawing, probe  # noqa: E402
from make import ALL  # noqa: E402

SCENES = Path.home() / "pkvision-data/construct_2026-12-18"
CLIPS = {c["id"]: c for c in json.loads((WORK / "pkvision/benchmarks/construct_v1/manifest.json").read_text())["clips"]}
LAGS = {row["id"]: row["lag"] for row in json.loads((WORK / "night/vs_scene.json").read_text())}
OUT = Path(__file__).resolve().parents[1] / "figures"
NAMES = list(probe.JOINTS)
LIMB_JOINTS = {
    "Hips": 0, "Spine": 3, "Chest": 9, "Neck": 12, "Head": 15, "UpperArm.L": 16, "UpperArm.R": 17,
    "Forearm.L": 18, "Forearm.R": 19, "Hand.L": 20, "Hand.R": 21, "Thigh.L": 1, "Thigh.R": 2,
    "Shin.L": 4, "Shin.R": 5, "Foot.L": 7, "Foot.R": 8,
}
CAMERA = camera(0, 0) @ np.diag([1.0, -1.0, -1.0])
GOOD, BAD = "c04", "c34"
FAILED = ("c01", "c02", "c03", "c05", "c10", "c21", "c24", "c27", "c34", "c40", "c41", "c42", "c45")
STRIP = tuple(range(1, 30, 4))


def marks():
    key = json.loads((WORK / "night/opus_key_c.json").read_text())
    found = {}
    for part in "ab":
        for blind, answer in json.loads((WORK / f"blind56c/answers_{part}.json").read_text()).items():
            found[key[blind]] = answer
    return found


def scene_points(clip, times):
    index = json.loads((SCENES / "snapshot.json").read_text())["clips"]
    uid = next(c["uid"] for c in index if c["uid"].startswith(clip["scene"]))
    doc, blob = probe.read_glb(SCENES / "scenes" / uid / "scene.glb")
    grid, points = probe.positions(doc, blob, probe.performer_animations(doc)[0])
    at = np.clip(times + grid[0], grid[0], grid[-1])
    return {n: np.stack([np.interp(at, grid, points[n][:, k]) for k in range(3)], -1) for n in NAMES}


def frames(cloud):
    return np.stack(probe.body({n: cloud[:, k] for k, n in enumerate(NAMES)}), -1)


def centred(points):
    cloud = np.stack([points[n] for n in NAMES], 1)
    cloud = cloud - cloud.mean(1, keepdims=True)
    return cloud / np.sqrt((cloud**2).sum(2).mean())


def trace(clip_id, answer):
    clip = CLIPS[clip_id]
    raw = np.load(WORK / f"night/nlf_construct/{clip_id}.npz")
    joints, _ = choose(raw["joints"], raw["unc"])
    fps, margin = clip["fps"], round(0.04 * clip["fps"])
    first = max(0, int(answer["takeoff_frame"]) - 1 - margin)
    last = min(len(joints) - 1, int(answer["landing_frame"]) - 1 + margin)
    video = count(joints, first, last)
    points = scene_points(clip, (np.arange(first, last + 1) + LAGS[clip_id]) / fps)
    long, side, _ = probe.body(points)
    axis, _ = probe.somersault(long)
    reference = probe.twist_about(long, side, axis)
    a, b = centred({n: joints[first : last + 1, SMPL[n]] for n in NAMES}), centred(points)
    u, _, vt = np.linalg.svd(np.einsum("tji,tjk->ik", a, b))
    align = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    ours, theirs = frames(np.einsum("ij,tnj->tni", align.T, a)), frames(b)
    gap = np.degrees(np.arccos(np.clip((np.einsum("tij,tij->t", ours, theirs) - 1) / 2, -1, 1)))
    ours_twist, theirs_twist = video["about"], reference - reference[0]
    if abs(ours_twist[-1] + theirs_twist[-1]) < abs(ours_twist[-1] - theirs_twist[-1]):
        theirs_twist = -theirs_twist
    return {"time": np.arange(last - first + 1) / fps, "video": ours_twist, "reference": theirs_twist, "gap": gap, "joints": joints[first : last + 1]}


def split(row):
    steps = np.diff(row["video"] - row["reference"])
    wrong = (row["gap"][1:] > 90) | (row["gap"][:-1] > 90)
    return steps[wrong].sum(), steps[~wrong].sum()


def spans(gap, time):
    step = time[1] - time[0]
    wrong = np.flatnonzero(gap > 90)
    if not len(wrong):
        return []
    groups = np.split(wrong, np.flatnonzero(np.diff(wrong) > 1) + 1)
    return [(time[g[0]] - step / 2, time[g[-1]] + step / 2) for g in groups]


def coords(x, y):
    return " ".join(f"({a:.3f},{b:.3f})" for a, b in zip(x, y))


def panel(row, title, options):
    shade = "\n".join(
        rf"\fill[pkgry!35] (axis cs:{max(0, a):.3f},-0.75) rectangle (axis cs:{min(row['time'][-1], b):.3f},1.25);" for a, b in spans(row["gap"], row["time"])
    )
    return rf"""\begin{{axis}}[pktrace, {options}, xmax={row['time'][-1]:.3f}, title={{{title}}}]
{shade}
\addplot[pkink, densely dashed, line width=0.9pt] coordinates {{{coords(row['time'], row['reference'])}}};
\addplot[pkbod, line width=1.2pt] coordinates {{{coords(row['time'], row['video'])}}};
\end{{axis}}"""


def strip(row):
    out = []
    for column, k in enumerate(STRIP):
        joints = row["joints"][k]
        points = np.zeros((len(ALL), 3))
        size = np.median(np.linalg.norm(row["joints"][:, 12] - row["joints"][:, 0], axis=1))
        front = np.cross(joints[16] - joints[17], joints[12] - joints[0])
        for i, name in enumerate(ALL):
            points[i] = joints[15] + 0.22 * size * front / np.linalg.norm(front) if name == "Face" else joints[LIMB_JOINTS[name]]
        points = (points - (joints[0] + joints[12]) / 2) * 0.5 / size
        wrong = row["gap"][k] > 90
        x = 0.55 + 1.05 * column
        if wrong:
            out.append(rf"\fill[pkgry!35] ({x - 0.56:.2f},-0.62) rectangle ({x + 0.56:.2f},0.62);")
        out.append(rf"\begin{{scope}}[shift={{({x:.2f},0)}}]{drawing(points, CAMERA, 0.78)}\end{{scope}}")
        out.append(rf"\node[anchor=north] at ({x:.2f},-0.64) {{{row['time'][k]:.2f}}};")
    return "\n".join(out)


def main():
    answers = marks()
    for clip_id in FAILED:
        row = trace(clip_id, answers[clip_id])
        wrong, rest = split(row)
        print(f"{clip_id} {CLIPS[clip_id]['name'][:36]:36} frames {len(row['gap'])} wrong {int((row['gap'] > 90).sum())} twist gap {wrong + rest:+.2f} there {wrong:+.2f} elsewhere {rest:+.2f}")
    good, bad = trace(GOOD, answers[GOOD]), trace(BAD, answers[BAD])
    text = rf"""\begin{{figure}}[t]
\centering
\definecolor{{pkbod}}{{HTML}}{{D9822B}}
\definecolor{{pkgry}}{{HTML}}{{8A8A8A}}
\definecolor{{pkink}}{{HTML}}{{222222}}
\colorlet{{rotorange}}{{pkbod}}
\pgfplotsset{{pktrace/.style={{
  scale only axis, height=1.75cm, width=3.3cm, xmin=0, ymin=-0.75, ymax=1.25, axis lines*=left, axis line style={{draw=pkgry}}, tick style={{draw=none}},
  ytick={{-0.5,0,0.5,1}}, yticklabels={{$-$0.5,0,0.5,1}}, ymajorgrids, grid style={{draw=pkgry!30, line width=0.4pt}}, axis on top=false,
  xlabel={{seconds}}, text=pkink, tick label style={{font=\scriptsize, text=pkink}}, label style={{font=\scriptsize, text=pkink}}, xlabel style={{yshift=0pt}}, ylabel style={{yshift=-1pt}},
  title style={{font=\scriptsize\bfseries, text=pkink, at={{(0,1)}}, anchor=south west, inner sep=0pt, yshift=3pt, align=left}}}}}}
\begin{{tikzpicture}}[
  x=1cm, y=1cm, text=pkink, every node/.style={{font=\scriptsize, inner sep=1pt}},
  rotleft/.style={{draw=rotorange!75!black, line width=1.3pt, line cap=round}},
  rotright/.style={{draw=rotorange!55, line width=1.3pt, line cap=round}},
  rotchest/.style={{draw=rotorange!75!black, fill=rotorange, line width=1.1pt, line join=round}},
  rotback/.style={{draw=rotorange!75!black, fill=white, line width=1.1pt, line join=round}},
  rotneck/.style={{draw=rotorange!75!black, line width=1.1pt}},
  rothead/.style={{draw=rotorange!75!black, fill=rotorange!35, line width=0.5pt}},
  rotnose/.style={{draw=rotorange!75!black, line width=1pt, line cap=round}}]
{panel(good, r"(a) 2 flips, 1 twist: read right", r"name=good, ylabel={turns of twist}")}
{panel(bad, r"(b) 3 flips, no twist: read wrong", r"at={(good.south east)}, xshift=0.75cm, anchor=south west")}
\begin{{scope}}[shift={{(-0.75,-1.72)}}]
\node[anchor=west, font=\scriptsize\bfseries] at (0,0.86) {{(c) The body rebuilt from the video of (a), at eight moments (seconds)}};
{strip(good)}
\end{{scope}}
\end{{tikzpicture}}
\caption{{\textbf{{Wrong facing on real video (exploratory).}} Twist turned between take-off and landing: video body (orange) and reference body (dashed) for two moves of Parkour Theory~\cite{{parkourtheory2026}}. Grey: the video body faces more than 90$^\circ$ away from the scene. (b)~In two short grey stretches the twist jumps, and it does not come back. (c)~Chest filled, back white, left limbs dark.}}
\label{{fig:trace}}
\end{{figure}}
"""
    (OUT / "fig_trace.tex").write_text(text)


if __name__ == "__main__":
    main()
