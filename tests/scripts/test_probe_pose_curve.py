import numpy as np
import pytest

from scripts import probe_pose_curve as curve


def person() -> np.ndarray:
    joints = np.zeros((16, 3), np.float32)
    joints[[2, 3, 12, 13]] = [[400, 300, 1], [440, 300, 1], [400, 200, 1], [440, 200, 1]]
    return joints


def test_cache_centres_the_person_at_the_model_scale():
    placed = curve.moved(person(), curve.cache_matrix(person()))
    seen = placed[placed[:, 2] > 0, :2]
    assert np.allclose((seen.min(0) + seen.max(0)) / 2, curve.CACHE / 2, atol=1e-3)
    assert np.isclose(np.ptp(seen[:, 1]), curve.INPUT / (curve.CROP_MARGIN * curve.BOX_PAD), atol=1e-3)


def test_augmentation_keeps_the_person_centre_in_the_middle():
    rng = np.random.default_rng(0)
    centre = np.array([[curve.CACHE / 2, curve.CACHE / 2, 1]], np.float32)
    for _ in range(50):
        matrix, _ = curve.augment_matrix(rng)
        assert np.allclose(curve.moved(centre, matrix)[0, :2], curve.INPUT / 2, atol=1e-3)
        zoom = np.hypot(matrix[0, 0], matrix[0, 1])
        assert 1 / (1 + curve.SCALE) - 1e-6 <= zoom <= 1 / (1 - curve.SCALE) + 1e-6


def test_mirror_swaps_left_and_right():
    joints = person()
    joints[:, :2] -= 300
    image = np.zeros((curve.INPUT, curve.INPUT, 3), np.uint8)
    image[:, 0] = 255
    flipped, out = curve.mirrored(image, joints)
    assert flipped[0, -1, 0] == 255
    assert np.allclose(out[3, :2], [curve.INPUT - 1 - joints[2, 0], joints[2, 1]])
    assert np.allclose(out[12, :2], [curve.INPUT - 1 - joints[13, 0], joints[13, 1]])


def test_sample_drops_joints_that_leave_the_crop():
    pytest.importorskip("cv2")
    crop = np.zeros((curve.CACHE, curve.CACHE, 3), np.uint8)
    joints = np.zeros((16, 3), np.float32)
    joints[0], joints[1] = [curve.CACHE / 2, curve.CACHE / 2, 1], [5, 5, 1]
    image, placed = curve.sample(crop, joints, curve.centre_matrix(), False)
    assert image.shape == (curve.INPUT, curve.INPUT, 3)
    assert np.allclose(placed[0], [curve.INPUT / 2, curve.INPUT / 2, 1])
    assert placed[1, 2] == 0


def test_learning_rate_is_scaled_to_the_batch_and_drops_twice():
    assert np.isclose(curve.learning_rate(0, 1000, 16), 2.5e-4)
    assert np.isclose(curve.learning_rate(799, 1000, 16), 2.5e-4)
    assert np.isclose(curve.learning_rate(800, 1000, 16), 2.5e-5)
    assert np.isclose(curve.learning_rate(950, 1000, 16), 2.5e-6)


def smart_frame(name: str, missing: int | None = None) -> dict:
    joints = [[100.0 + i, 200.0 + i, 0.0] for i in range(25)]
    if missing is not None:
        joints[missing] = [-1.0, -1.0, 2.0]
    return {"img_name": name, "joints": joints}


def test_split_holds_out_whole_videos():
    videos = [f"video{i}" for i in range(40)]
    kept, held = curve.split(videos, {video: 30 for video in videos})
    assert not set(kept) & set(held) and set(kept) | set(held) == set(videos)
    assert len(held) == -(-curve.VALIDATION // 30)
    assert curve.split(videos, {video: 30 for video in videos}) == (kept, held)


def test_smart_joints_land_on_the_mpii_slots_the_counter_reads():
    joints = np.array([[i, 10 * i, 1] for i in range(25)], np.float32)
    mpii = curve.to_mpii(joints)
    assert mpii[13].tolist() == [5, 50, 1] and mpii[12].tolist() == [2, 20, 1]
    assert mpii[3].tolist() == [12, 120, 1] and mpii[2].tolist() == [9, 90, 1]
    assert mpii[8, 2] == 0 and mpii[9, 2] == 0


def test_frames_need_an_image_and_a_placed_torso():
    clips = [{"VideoName": 7, "frames": [smart_frame("a.jpg"), smart_frame("b.jpg", missing=9), smart_frame("c.jpg", missing=0),
                                         smart_frame("gone.jpg"), {"img_name": "d.jpg", "joints": []}, smart_frame("a.jpg")]}]
    frames = curve.labelled_frames(clips, {"a.jpg", "b.jpg", "c.jpg", "d.jpg"})
    assert [(video, name) for video, name, _ in frames] == [("7", "a.jpg"), ("7", "c.jpg")]
    assert frames[1][2][0, 2] == 0 and frames[1][2][1, 2] == 1


def test_pools_are_drawn_outside_the_held_videos():
    frames = [(f"video{i % 30}", f"{i}.jpg", np.zeros((25, 3), np.float32)) for i in range(9000)]
    picks = curve.chosen(frames)
    held_videos = {frames[i][0] for i in picks["held"]}
    assert len(picks["held"]) == curve.VALIDATION and len(set(picks["pool_s0"])) == curve.POOL
    assert not held_videos & {frames[i][0] for i in picks["pool_s0"] + picks["pool_s1"]}
    assert picks["pool_s0"] != picks["pool_s1"] and curve.chosen(frames) == picks
