import sys
from pathlib import Path

import cv2
import numpy as np

HOME = Path.home()
DEMO = HOME / "pkvision-work/demo"
OUT = Path(__file__).resolve().parents[1] / "figures"
CORK = [450, 460, 464, 468, 472, 478]
CROP, HEIGHT, SS = 1360, 620, 2
ORANGE = np.float32([28, 74, 255])
LIGHT = np.float32([-0.35, -0.6, -0.72])

body = np.load(sys.argv[1])
index = {int(f): k for k, f in enumerate(body["frames"])}
faces = body["faces"]
boxes = np.load(DEMO / "track.npz")["B"]
lines = np.load(DEMO / "mesh_lines.npy")


def project(k):
    v = body["pred_vertices"][k] + body["pred_cam_t"][k].reshape(1, 3)
    p = v[:, :2] * float(np.ravel(body["focal_length"][k])[0]) / v[:, 2:] + 384
    back = np.linalg.inv(np.vstack([body["A"][k], [0, 0, 1]]))
    return (np.c_[p, np.ones(len(p))] @ back.T)[:, :2], v


def draw(img, k, top, view=lambda p: p, wires=lines):
    p, v = project(k)
    p = view(p - [0, top]) * SS
    n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    vn = np.zeros_like(v)
    for c in range(3):
        np.add.at(vn, faces[:, c], n)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9
    shade = vn[faces].mean(1)
    shade *= np.where(shade[:, 2:] > 0, -1, 1)
    lit = 0.45 + 0.6 * np.clip(shade @ LIGHT, 0, 1)
    h, w = img.shape[0] * SS, img.shape[1] * SS
    layer, mask = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
    depth, wire = np.full((h, w), 1e9, np.float32), np.zeros((h, w), np.uint8)
    q = np.round(p[faces] * 16).astype(np.int32)
    for f in np.argsort(-v[faces, 2].mean(1)):
        cv2.fillConvexPoly(layer, q[f], np.clip(ORANGE * lit[f], 0, 255).tolist(), 8, 4)
        cv2.fillConvexPoly(mask, q[f], 255, 8, 4)
        cv2.fillConvexPoly(depth, q[f], float(v[faces[f], 2].mean()), 8, 4)
    for a, b in wires:
        hits = 0
        for u in (0.15, 0.5, 0.85):
            x, y = np.clip(p[a] * (1 - u) + p[b] * u, 0, [w - 1, h - 1]).astype(int)
            hits += v[a, 2] * (1 - u) + v[b, 2] * u <= depth[y, x] + 0.035
        if hits >= 2:
            cv2.line(wire, *(tuple(int(c) for c in np.round(p[j] * 16)) for j in (a, b)), 255, 3, cv2.LINE_AA, 4)
    size = (img.shape[1], img.shape[0])
    layer = cv2.resize(layer, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    a = cv2.resize(mask, size, interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    l = cv2.resize(wire, size, interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255 * 0.75
    layer = layer * (1 - l) + 255 * l
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., None].astype(np.float32)
    base = 255 - (255 - (0.75 * grey + 0.25 * img)) * 0.55
    return np.clip(base * (1 - 0.88 * a) + layer * 0.88 * a, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    frames, cap = {}, cv2.VideoCapture(str(DEMO / "run_sdr.mov"))
    for i in range(max(CORK) + 1):
        ok, frame = cap.read()
        if i in CORK:
            frames[i] = frame

    for k, i in enumerate(CORK, 1):
        top = int(np.clip((boxes[i][1] + boxes[i][3]) / 2 - CROP / 2, 0, 1920 - CROP))
        out = draw(frames[i][top : top + CROP], index[i], top)
        out = cv2.resize(out, (round(out.shape[1] * HEIGHT / CROP), HEIGHT), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"fig_teaser_mesh{k}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
