import numpy as np
import pytest

from scripts import probe_orientation_reader as reader


def about(axis: int, degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    out = np.eye(3)
    out[i, i], out[i, j], out[j, i], out[j, j] = c, -s, s, c
    return out


def described(frame: np.ndarray) -> dict:
    spine, chest = frame[:, 1], frame[:, 2]
    lean = np.degrees(np.arcsin(np.clip(spine[2], -1, 1)))
    tilt = min(reader.TILTS, key=lambda name: abs(reader.TILTS[name] - lean))
    clock = round(((90 - np.degrees(np.arctan2(spine[1], spine[0]))) / 30) % 12 * 2) / 2
    toward = reader.CAMERA - spine * (reader.CAMERA @ spine)
    toward /= np.linalg.norm(toward)
    turned = np.degrees(np.arctan2(chest @ np.cross(spine, toward), chest @ toward))
    return {"clock": clock, "facing": reader.FACINGS[round(-turned / 45) % 8], "tilt": tilt}


def trick(start: np.ndarray, somersault: float, twist: float, frames: int = 24) -> list[dict]:
    steps = np.linspace(0, 1, frames)
    return [described(start @ about(0, somersault * t) @ about(1, twist * t)) for t in steps]


FACING_RIGHT = about(1, 90)
FACING_CAMERA = np.eye(3)


def test_body_frame_is_a_rotation_with_the_named_side_towards_the_camera():
    for facing in reader.FACINGS:
        frame = reader.body_frame(2.5, facing, "head_toward")
        assert np.allclose(frame.T @ frame, np.eye(3), atol=1e-9) and np.linalg.det(frame) == pytest.approx(1.0)
    assert reader.body_frame(12, "chest", "flat")[:, 2] @ reader.CAMERA == pytest.approx(1.0)
    assert reader.body_frame(12, "left", "flat")[:, 0] @ reader.CAMERA == pytest.approx(1.0)
    assert reader.body_frame(6, "back", "flat")[:, 2] @ reader.CAMERA == pytest.approx(-1.0)


def test_described_reads_back_what_body_frame_builds():
    for clock in (12.0, 1.5, 4.0, 7.5, 10.0):
        for facing in reader.FACINGS:
            for tilt in reader.TILTS:
                entry = described(reader.body_frame(clock, facing, tilt))
                assert (entry["clock"] % 12, entry["facing"], entry["tilt"]) == (clock % 12, facing, tilt)


@pytest.mark.parametrize("start", [FACING_RIGHT, FACING_RIGHT.T, FACING_CAMERA])
@pytest.mark.parametrize("somersault,twist,flip,twists,direction", [
    (360, 0, 1.0, 0.0, "forward"),
    (-360, 0, 1.0, 0.0, "backward"),
    (-720, 0, 2.0, 0.0, "backward"),
    (-360, 360, 1.0, 1.0, "backward"),
    (-360, -720, 1.0, 2.0, "backward"),
    (360, 180, 1.0, 0.5, "forward"),
    (0, 360, 0.0, 1.0, "none"),
])
def test_counts_synthetic_tricks(start, somersault, twist, flip, twists, direction):
    out = reader.counts(trick(start, somersault, twist))
    assert (out["flip"], out["twist"], out["direction"]) == (flip, twists, direction)


def test_counts_skips_unread_frames_and_reports_them():
    frames = trick(FACING_RIGHT, -360, 360)
    frames[5] = frames[11] = None
    out = reader.counts(frames)
    assert (out["flip"], out["twist"], out["frames_read"], out["frames"]) == (1.0, 1.0, 22, 24)


def test_counts_side_somersault_is_named_side():
    frames = [described(FACING_CAMERA @ about(2, 360 * t)) for t in np.linspace(0, 1, 24)]
    out = reader.counts(frames)
    assert (out["flip"], out["twist"], out["direction"]) == (1.0, 0.0, "side")


def test_sampled_spans_the_window_with_24_frames():
    wanted = reader.sampled(10, 79)
    assert (len(wanted), wanted[0], wanted[-1]) == (reader.FRAMES, 10, 79) and wanted == sorted(wanted)


def test_consecutive_takes_every_frame_until_the_limit_then_thins():
    assert reader.consecutive(10, 20) == list(range(10, 21))
    long = reader.consecutive(0, 2 * reader.STRIP_LIMIT + 9)
    assert long[:3] == [0, 3, 6] and len(long) <= reader.STRIP_LIMIT


def test_sheet_pads_the_last_row():
    tiles = [np.full((4, 3, 3), n, np.uint8) for n in range(1, 6)]
    page = reader.sheet(tiles, 4)
    assert page.shape == (8, 12, 3) and page[4:, 3:].max() == 0 and page[5, 1, 0] == 5
