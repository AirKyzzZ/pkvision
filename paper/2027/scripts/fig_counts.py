import json
import runpy
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = Path.home() / "pkvision-work/body3d/demo_run"
OUT = HERE.parent / "figures"
ROWS = {"flip": "wall flip", "twist": "swing 360", "cork": "speed step cork"}
SIZE, METRE = 300, 290

sys.argv = ["fig_teaser_mesh.py", str(RUN / "trick_bodies.npz"), "import"]
mesh = runpy.run_path(str(HERE / "fig_teaser_mesh.py"), run_name="mesh")
counts = {c["name"]: c for c in json.load(open(RUN / "counts.json"))}
tex = []
for row, start in ROWS.items():
    trick = next(c for n, c in counts.items() if n.startswith(start))
    grid = [int(i) for i in np.round(np.linspace(trick["a"], trick["b"], 13))]
    picks = [grid[i] for i in (1, 3, 5, 7, 9, 11)]
    strip = []
    for i in picks:
        v = mesh["project"](mesh["index"][i])[1][:, :2]
        mid = (v.min(0) + v.max(0)) / 2
        view = lambda p: (v - mid) * METRE + 300
        img = mesh["draw"](np.full((600, 600, 3), 255, np.uint8), mesh["index"][i], 0, view, ())
        strip.append(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(OUT / f"fig_counts_{row}.jpg"), cv2.hconcat(strip), [cv2.IMWRITE_JPEG_QUALITY, 92])
    a, b = trick["a"], trick["b"]
    for k, name in ((1, "flip"), (2, "twist")):
        points = " ".join(f"({(c[0] - a) / (b - a):.3f},{c[k]:.3f})" for c in trick["curve"])
        tex.append(f"\\expandafter\\def\\csname pkcurve{row}{name}\\endcsname{{(0,0) {points}}}")
        tex.append(f"\\expandafter\\def\\csname pkvalue{row}{name}\\endcsname{{{trick['raw'][k - 1]:.2f}}}")
    print(row, trick["raw"], [(c[0], round(c[1], 2), round(c[2], 2)) for c in trick["curve"]][::3])
(OUT / "fig_counts_curves.tex").write_text("\n".join(tex) + "\n")
