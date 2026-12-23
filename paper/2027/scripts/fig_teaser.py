import json
from pathlib import Path

import cv2
import numpy as np

HOME = Path.home()
DEMO = HOME / "pkvision-work/demo"
OUT = Path(__file__).resolve().parents[1] / "figures"
FPS, S = 30, 1080 / 315
RUN_HEIGHT, RUN_GAP, TEXT_WIDTH = 460, 0.12, 17.4
RUN = {
    "side flip": (24, 88, 155, 1.22, 180),
    "castaway": (142, 75, 105, 1.33, 180),
    "swing 360": (292, 50, 185, 1.10, 215),
    "A-twist": (354, 0, 72, 1.00, 310),
    "handspring": (540, 0, 115, 0.913, 345),
    "wall flip": (628, 60, 245, 1.33, 150),
}
CORK = [450, 460, 464, 468, 472, 478]
CORK_HEIGHT, CORK_CM, BODY_SCALE = 1360, 1.55, 0.95
LEFT = [(5, 7), (7, 9), (11, 13), (13, 15)]
RIGHT = [(6, 8), (8, 10), (12, 14), (14, 16)]
TRUNK = [(5, 6), (11, 12), (5, 11), (6, 12)]

run = json.load(open(HOME / "pkvision-work/swarm/fullrun/kept_m1_checked.json"))[0]
track = np.load(DEMO / "track.npz")
P, B = track["P"], track["B"]

wanted = {v[0] for v in RUN.values()} | set(CORK)
frames, cap = {}, cv2.VideoCapture(str(DEMO / "run_sdr.mov"))
for i in range(max(wanted) + 1):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"run_sdr.mov stops at frame {i}")
    if i in wanted:
        frames[i] = frame


def save(name, img, height):
    img = cv2.resize(img, (round(img.shape[1] * height / img.shape[0]), height), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


tex = []
aspects = [v[3] for v in RUN.values()]
height_cm = (TEXT_WIDTH - RUN_GAP * (len(RUN) - 1)) / sum(aspects)
x = 0
for k, (frame, x0, y0, aspect, h) in enumerate(RUN.values(), 1):
    w = h * aspect
    a, b, c, d = (round(v * S) for v in (y0, y0 + h, x0, min(315, x0 + w)))
    save(f"fig_teaser_run{k}.jpg", frames[frame][a:b, c:d], RUN_HEIGHT)
    tex.append(f"\\expandafter\\def\\csname pkrunx{k}\\endcsname{{{x + aspect * height_cm / 2:.3f}}}")
    x += aspect * height_cm + RUN_GAP
tex.append(f"\\def\\pkrunh{{{height_cm:.3f}}}")

for k, t in enumerate(run["tricks"], 1):
    for key, name in (("start", "a"), ("end", "b")):
        tex.append(f"\\expandafter\\def\\csname pktime{name}{k}\\endcsname{{{t[key] / run['seconds'] * TEXT_WIDTH:.3f}}}")

for k, i in enumerate(CORK, 1):
    top = int(np.clip((B[i][1] + B[i][3]) / 2 - CORK_HEIGHT / 2, 0, 1920 - CORK_HEIGHT))
    save(f"fig_teaser_cork{k}.jpg", frames[i][top : top + CORK_HEIGHT], 620)
    p = P[i]
    seen = p[5:][~np.isnan(p[5:]).any(1)]
    mid = (seen.min(0) + seen.max(0)) / 2
    q = (p - mid) * [1, -1] * CORK_CM / 1080 * BODY_SCALE
    lines = [f"\\expandafter\\def\\csname pkbody{k}\\endcsname{{%"]
    for style, pairs in (("pkright", RIGHT), ("pktrunk", TRUNK), ("pkleft", LEFT)):
        for a, b in pairs:
            if not np.isnan(q[[a, b]]).any():
                lines.append(f"\\draw[{style}] ({q[a][0]:.3f},{q[a][1]:.3f}) -- ({q[b][0]:.3f},{q[b][1]:.3f});%")
    head = q[:5][~np.isnan(q[:5]).any(1)]
    if len(head):
        lines.append(f"\\draw[pkhead] ({head.mean(0)[0]:.3f},{head.mean(0)[1]:.3f}) circle[radius=0.12];%")
    tex += lines + ["}"]
    print(f"cork {k}: frame {i}, {i / FPS:.2f} s, joints lost {np.where(np.isnan(p).any(1))[0].tolist()}")

(OUT / "fig_teaser_body.tex").write_text("\n".join(tex) + "\n")
size = sum(f.stat().st_size for f in OUT.glob("fig_teaser_*.jpg"))
print(f"pictures {size / 1e6:.2f} MB, run row {height_cm:.2f} cm")
