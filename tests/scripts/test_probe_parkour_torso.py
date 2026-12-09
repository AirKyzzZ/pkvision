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
