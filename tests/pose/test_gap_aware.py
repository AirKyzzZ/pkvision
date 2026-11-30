import numpy as np
import pytest

from core.pose.gap_aware import count_flips, trusted_torso, unwrap_with_rate
from core.pose.rule_counters import L_HIP, L_SH, R_HIP, R_SH, count

FPS = 25.0


def spinning(turns: float, frames: int = 50, lead: int = 8, torso: float = 100.0) -> np.ndarray:
    """A torso that stands still, makes `turns` turns at a steady rate, then stands still."""
    angle = np.concatenate([np.zeros(lead), np.linspace(0, 2 * np.pi * turns, frames), np.full(lead, 2 * np.pi * turns)])
    kps = np.zeros((len(angle), 17, 3), np.float32)
    up = np.stack([np.sin(angle), -np.cos(angle)], 1) * torso
    side = np.stack([np.cos(angle), np.sin(angle)], 1) * 20
    centre = np.array([640.0, 360.0])
    kps[:, L_HIP, :2], kps[:, R_HIP, :2] = centre - side, centre + side
    kps[:, L_SH, :2], kps[:, R_SH, :2] = centre + up - side, centre + up + side
    kps[:, [L_SH, R_SH, L_HIP, R_HIP], 2] = 0.9
    return kps


@pytest.mark.parametrize("turns", [1.0, 2.5, 3.5])
def test_counts_whole_and_half_turns_on_a_clean_track(turns):
    assert count_flips(spinning(turns, frames=int(turns * 20)), FPS).flip == turns


def test_recovers_the_turns_made_inside_a_gap_where_the_frozen_counter_does_not():
    kps = spinning(3.5)
    kps[24:34, :, 2] = 0.0
    assert count_flips(kps, FPS).flip == 3.5
    assert count(kps, FPS).flip < 3.5


def test_ignores_a_bystander_sized_skeleton_and_a_one_frame_flip():
    kps = spinning(2.5)
    kps[20] = spinning(0.0, torso=40.0)[0]
    flipped = kps[30].copy()
    kps[30, [L_SH, R_SH]], kps[30, [L_HIP, R_HIP]] = flipped[[L_HIP, R_HIP]], flipped[[L_SH, R_SH]]
    t, _ = trusted_torso(kps)
    assert 20 not in t and 30 not in t
    assert count_flips(kps, FPS).flip == 2.5


def test_flight_cap_stops_the_count():
    assert count_flips(spinning(4.0, frames=100), FPS, max_flight_s=2.0).flip == 2.0


def test_abstains_without_a_torso_and_answers_zero_without_motion():
    assert count_flips(np.zeros((30, 17, 3), np.float32), FPS).flip is None
    assert count_flips(spinning(0.0), FPS).flip == 0.0


def test_unwrap_follows_the_rate_across_a_gap():
    t = np.array([0, 1, 2, 3, 9, 10])
    true = 40.0 * t
    wrapped = (true + 180) % 360 - 180
    assert np.allclose(unwrap_with_rate(t, wrapped), true)
