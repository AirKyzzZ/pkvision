import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_body_vs_scene import compared  # noqa: E402

FRAMES, FPS = 60, 30


def moving() -> np.ndarray:
    rest = np.array([[0, 0, 0], [0, 0.5, 0], [0.1, 0, 0], [-0.1, 0, 0], [0.2, 0.45, 0], [-0.2, 0.45, 0], [0.1, -0.4, 0.1], [-0.1, -0.4, 0.1], [0.1, -0.8, 0], [-0.1, -0.8, 0]], float)
    a = np.linspace(0, 2 * np.pi, FRAMES)
    c, s, o, i = np.cos(a), np.sin(a), np.zeros(FRAMES), np.ones(FRAMES)
    turn = np.moveaxis(np.array([[i, o, o], [o, c, -s], [o, s, c]]), -1, 0)
    return np.einsum("tij,nj->tni", turn, rest)


def test_another_camera_and_size_is_no_error():
    truth, grid = moving(), np.arange(FRAMES) / FPS
    camera = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    out = compared(3 * truth @ camera, FPS, grid, truth)
    assert out["lag_frames"] == 0 and out["orientation_deg"] < 0.1 and out["pose_error"] < 1e-6


def test_facing_the_wrong_way_shows():
    truth, grid = moving(), np.arange(FRAMES) / FPS
    wrong = truth.copy()
    wrong[:15, [2, 3, 4, 5, 6, 7, 8, 9]] = truth[:15, [3, 2, 5, 4, 7, 6, 9, 8]]
    assert abs(compared(wrong, FPS, grid, truth)["share_over_90"] - 0.25) < 0.03
