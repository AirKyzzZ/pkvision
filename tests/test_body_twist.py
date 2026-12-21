import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_body_twist import steadiest, turns  # noqa: E402

FRAMES = 60


def about(axis: str, angle: np.ndarray) -> np.ndarray:
    c, s, o, i = np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)
    rows = {"x": [[i, o, o], [o, c, -s], [o, s, c]], "y": [[c, o, s], [o, i, o], [-s, o, c]]}[axis]
    return np.moveaxis(np.array(rows), -1, 0)


def athlete(flips: float, twists: float) -> np.ndarray:
    rest = np.zeros((24, 3))
    rest[12] = rest[13] = rest[14] = [0, -0.5, 0]
    rest[3], rest[6], rest[9] = [0, -0.1, 0], [0, -0.2, 0], [0, -0.3, 0]
    for left, right, width, height in ((1, 2, 0.1, 0.05), (16, 17, 0.2, -0.45), (4, 5, 0.1, 0.45), (7, 8, 0.1, 0.9)):
        rest[left], rest[right] = [width, height, 0], [-width, height, 0]
    time = np.linspace(0, 1, FRAMES)
    turn = about("x", 2 * np.pi * flips * time) @ about("y", 2 * np.pi * twists * time)
    return np.einsum("tij,nj->tni", turn, rest)


@pytest.mark.parametrize("flips,twists", [(1, 0), (1, 0.5), (1, 1), (1, 2), (1, 3), (2, 1), (0, 1)])
def test_counts_the_twist(flips, twists):
    assert turns(athlete(flips, twists), 1, FRAMES, 25, flips)["twist"] == twists


def test_picks_the_right_image_rotation_and_turns_it_back():
    truth = athlete(1, 2)
    truth = truth - truth[:, :1]
    given = np.repeat(truth[:, None], 4, axis=1) + np.random.default_rng(0).normal(0, 0.3, (FRAMES, 4, 24, 3))
    unsure = np.full((FRAMES, 4, 24), 5.0)
    for frame in range(FRAMES):
        turn = (frame // 15) % 4
        x, y = truth[frame, :, 0], truth[frame, :, 1]
        for _ in range(turn):
            x, y = y, -x
        given[frame, turn] = np.stack([x, y, truth[frame, :, 2]], -1)
        unsure[frame, turn] = 1.0
    assert np.allclose(steadiest(given, unsure), truth, atol=1e-6)
