import numpy as np

from scripts import probe_parkour_torso as torso


def test_pool_keeps_available_unified_clips_outside_gold_and_blind():
    rows = [{"slug": "a", "source": "unified"}, {"slug": "b", "source": "fig"}, {"slug": "c", "source": "unified"},
            {"slug": "d", "source": "unified"}, {"slug": "e", "source": "unified"}]
    assert torso.pool(rows, {"c"}, {"a", "b", "c", "e"}) == ["a", "e"]


def test_drawn_is_a_seeded_permutation():
    slugs = [f"s{i}" for i in range(20)]
    assert torso.drawn(slugs, 0) == torso.drawn(slugs, 0)
    assert sorted(torso.drawn(slugs, 0)) == sorted(slugs)
    assert torso.drawn(slugs, 0) != torso.drawn(slugs, 1)


def test_middle_frame_stays_in_the_middle_of_the_clip():
    rng = np.random.default_rng(0)
    picks = [torso.middle_frame(rng, 60) for _ in range(200)]
    assert min(picks) >= 12 and max(picks) < 48


def test_wanted_frames_clamp_neighbours_to_the_clip():
    assert torso.wanted_frames(1, 10) == {"": 1, "_m4": 0, "_m2": 0, "_p2": 3, "_p4": 5}
    assert torso.wanted_frames(9, 10)["_p4"] == 9


UPRIGHT = np.array([[40, 20], [60, 20], [42, 80], [58, 80]], np.float32)


def keypoints(points: np.ndarray, confidence: float = 0.9) -> np.ndarray:
    out = np.zeros((17, 3), np.float32)
    out[[5, 6, 11, 12], :2] = points
    out[[5, 6, 11, 12], 2] = confidence
    return out


def test_axis_error_is_zero_for_the_same_torso_and_180_upside_down():
    assert torso.axis_error(UPRIGHT, UPRIGHT) < 0.1
    assert abs(torso.axis_error(UPRIGHT[[2, 3, 0, 1]], UPRIGHT) - 180) < 0.1


def test_axis_error_ignores_swapped_sides():
    assert torso.axis_error(UPRIGHT[[1, 0, 3, 2]], UPRIGHT) < 0.1


def test_axis_error_of_a_collapsed_torso_counts_as_wrong():
    assert torso.axis_error(np.full((4, 2), 50, np.float32), UPRIGHT) == 180.0


def test_reading_needs_a_box_and_confident_joints():
    box, nobody = np.array([0, 0, 100, 100], np.float32), np.zeros(4, np.float32)
    seen = torso.reading(keypoints(UPRIGHT), box, UPRIGHT)
    assert seen["read"] and seen["right"] and seen["error"] < 0.1
    assert torso.reading(keypoints(UPRIGHT), nobody, UPRIGHT)["right"] is False
    assert torso.reading(keypoints(UPRIGHT, 0.1), box, UPRIGHT) == {"read": False, "error": None, "right": False}


def test_reading_is_wrong_beyond_twenty_degrees():
    sideways = np.array([[20, 40], [20, 60], [80, 42], [80, 58]], np.float32)
    assert torso.reading(keypoints(sideways), np.array([0, 0, 100, 100], np.float32), UPRIGHT)["right"] is False


def test_holds_tells_a_point_inside_the_box():
    box = np.array([10, 10, 50, 50], np.float32)
    assert torso.holds(box, np.array([30, 30])) and not torso.holds(box, np.array([60, 30]))
    assert not torso.holds(np.zeros(4, np.float32), np.array([0, 0]))


def test_summary_counts_frames_gained_and_lost_against_the_baseline():
    right, wrong, unread = {"read": True, "error": 5.0, "right": True}, {"read": True, "error": 120.0, "right": False}, {"read": False, "error": None, "right": False}
    out = torso.summary([right, right, wrong, unread], [wrong, right, right, unread])
    assert out["right"] == "2/4" and out["read"] == "3/4" and out["off_by_over_90"] == "1/4"
    assert out["right_where_baseline_wrong"] == 1 and out["wrong_where_baseline_right"] == 1
