from scripts import probe_skeleton_parkour as parkour


def test_tally_scores_each_counter_against_the_clip_truth_and_splits_by_flip_count():
    truth = {"a": {"flip": 1.0, "twist": 0.0}, "b": {"flip": 1.0, "twist": 1.0}, "c": {"flip": 2.0, "twist": 0.0}}
    readings = {"a": {"gap_aware": 1.0, "frozen_flip": 1.0, "frozen_twist": 0.0},
                "b": {"gap_aware": 1.5, "frozen_flip": None, "frozen_twist": 1.0},
                "c": {"gap_aware": 2.0, "frozen_flip": 1.0, "frozen_twist": None}}
    out = parkour.tally(truth, readings)
    assert out["flip_gap_aware"] == "2/3" and out["flip_frozen"] == "1/3" and out["twist_frozen"] == "2/3"
    assert out["flip_gap_aware_by_truth"] == {"1.0": "1/2", "2.0": "1/1"}
