import numpy as np

from scripts import probe_skeleton_bakeoff as bakeoff


def skeleton(frames, confidence):
    keypoints = np.zeros((frames, 17, 3), np.float32)
    keypoints[:, :, 2] = confidence
    return keypoints


def test_summary_counts_an_unanswered_dive_as_wrong_and_pairs_the_arm_with_the_reference():
    true = [2.5] * 6 + [3.5] * 4
    predicted = [2.5] * 5 + [None] + [3.5, 3.5, 3.0, 2.5]
    reference = [2.5] * 6 + [3.5, 2.5, 3.5, 3.5]
    out = bakeoff.summarise(true, predicted, reference, [0.5] * 10)
    assert out["exact"] == 0.7 and out["answered"] == 9 and out["within_half"] == 0.8
    assert out["by_somersault"] == {"2.5": "5/6", "3.5": "2/4"}
    assert out["only_reference"] == 3 and out["only_arm"] == 1 and out["torso_frames"] == 0.5


def test_torso_share_needs_the_four_torso_joints_above_the_counter_threshold():
    keypoints = skeleton(4, 0.9)
    keypoints[0, bakeoff.TORSO[0], 2] = 0.1
    assert bakeoff.torso_share(keypoints) == 0.75 and bakeoff.torso_share(skeleton(0, 0.9)) == 0.0


def test_a_frame_with_no_stored_box_stays_empty_in_every_variant(monkeypatch):
    frames = [np.zeros((8, 8, 3), np.uint8)] * 2
    monkeypatch.setattr(bakeoff, "dive_frames", lambda key, ann: iter(frames))
    monkeypatch.setattr(bakeoff, "stored_boxes", lambda key: np.zeros((2, 4), np.float32))
    out = bakeoff.pose_dive(None, (1, 1), {})
    assert set(out) == set(bakeoff.VARIANTS) and all(v.shape == (2, 17, 3) and not v.any() for v in out.values())


def test_off_scale_confidences_are_brought_to_the_scale_the_counter_was_tuned_on():
    dives = [skeleton(3, 4.0), skeleton(2, 2.0)]
    assert bakeoff.torso_confidence_p95(dives) == 4.0
    out = bakeoff.rescaled(dives, 0.25)
    assert out[0][0, 0, 2] == 1.0 and out[1][0, 0, 2] == 0.5 and out[0].shape == (3, 17, 3)
