import json
import struct

import numpy as np
import pytest

from scripts.probe_construct_rotation import counted, performer_animations, positions, read_glb, scores

FPS = 30.0
RIGHT, UP, BACK = np.eye(3)


def turned(axis, angles):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angles)[:, None, None] * cross + (1 - np.cos(angles))[:, None, None] * (cross @ cross)


def figure(frames):
    offsets = {"Hips": [0, 0, 0], "Neck": [0, 0.5, 0]}
    for name, x in (("L", -1), ("R", 1)):
        offsets[f"UpperArm.{name}"] = [0.2 * x, 0.45, 0]
        offsets[f"Thigh.{name}"] = [0.1 * x, 0, 0]
        offsets[f"Shin.{name}"] = [0.1 * x, -0.4, -0.1]
        offsets[f"Foot.{name}"] = [0.1 * x, -0.8, 0]
    drift = np.linspace(0, 2, len(frames))[:, None] * np.array([0.0, 0.0, 1.0])
    return {name: frames @ np.array(offset, dtype=float) + drift for name, offset in offsets.items()}


def motion(flip_axis, flips, twists, lead=10, air=40, tail=10, tilt=0.0):
    ramp = np.concatenate([np.zeros(lead), np.linspace(0, 1, air), np.ones(tail)])
    lean = turned(BACK, np.full(len(ramp), tilt))
    return figure(turned(flip_axis, ramp * flips * 2 * np.pi) @ lean @ turned(UP, ramp * twists * 2 * np.pi))


@pytest.mark.parametrize(
    "axis, flips, twists, direction",
    [
        (RIGHT, 2, 2, "backward"),
        (RIGHT, 1, 0, "backward"),
        (-RIGHT, 1, 0, "forward"),
        (-RIGHT, 1, 1.5, "forward"),
        (BACK, 1, 0, "side"),
        (RIGHT, 3, 0.5, "backward"),
    ],
)
def test_counts_a_known_rotation(axis, flips, twists, direction):
    result = counted(motion(axis, flips, twists), FPS)
    assert (result["flip"], result["twist"], result["direction"]) == (flips, twists, direction)
    assert result["knees_bend_forward"] == 1.0


def test_a_twist_without_a_flip_has_no_direction():
    result = counted(motion(RIGHT, 0, 2), FPS)
    assert (result["flip"], result["twist"], result["direction"]) == (0, 2, "none")


def test_a_dive_that_comes_back_is_not_a_flip():
    angles = np.concatenate([np.linspace(0, -1.4, 12), np.linspace(-1.4, 0, 12), np.linspace(0, 2 * np.pi, 30), np.full(6, 2 * np.pi)])
    result = counted(figure(turned(RIGHT, angles)), FPS)
    assert (result["flip"], result["twist"], result["direction"]) == (1, 0, "backward")


def test_a_turn_on_the_ground_before_the_flip_is_left_out_of_the_twist():
    lead, air, tail = 30, 40, 10
    heading = np.concatenate([np.linspace(0, np.pi, lead), np.full(air + tail, np.pi)])
    ramp = np.concatenate([np.zeros(lead), np.linspace(0, 1, air), np.ones(tail)])
    result = counted(figure(turned(-RIGHT, ramp * 2 * np.pi) @ turned(UP, heading)), FPS)
    assert (result["flip"], result["twist"]) == (1, 0)
    assert result["twist_clip"] == pytest.approx(0.5, abs=0.05)


def test_a_tilted_flip_keeps_its_counts():
    result = counted(motion(RIGHT, 1, 1, tilt=0.5), FPS)
    assert (result["flip"], result["twist"], result["direction"]) == (1, 1, "backward")


def glb(path, frames=5):
    times = np.arange(frames, dtype="<f4") / 30
    half = np.linspace(0, np.pi / 2, frames) / 2
    spin = np.stack([np.zeros(frames), np.zeros(frames), np.sin(half), np.cos(half)], 1).astype("<f4")
    blob = times.tobytes() + spin.tobytes()
    names = ["Rig", "Hips", "Neck", "Thigh.L", "Thigh.R", "UpperArm.L", "UpperArm.R", "Shin.L", "Shin.R", "Foot.L", "Foot.R"]
    places = [[0, 1, 0], [0, 0, 0], [0, 0.5, 0], [-0.1, 0, 0], [0.1, 0, 0], [-0.2, 0.45, 0], [0.2, 0.45, 0], [-0.1, -0.4, 0], [0.1, -0.4, 0], [-0.1, -0.8, 0], [0.1, -0.8, 0]]
    nodes = [{"name": name, "translation": place} for name, place in zip(names, places)]
    nodes[0]["children"] = [1]
    nodes[1]["children"] = list(range(2, 11))
    doc = {
        "asset": {"version": "2.0"},
        "nodes": nodes,
        "skins": [{"joints": list(range(1, 11))}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": times.nbytes}, {"buffer": 0, "byteOffset": times.nbytes, "byteLength": spin.nbytes}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": frames, "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126, "count": frames, "type": "VEC4"},
        ],
        "animations": [
            {"name": "camera", "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}], "samplers": [{"input": 0, "output": 1}]},
            {"name": "performer", "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}], "samplers": [{"input": 0, "output": 1}]},
        ],
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + blob
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
    return path


def test_reads_joint_positions_through_the_parents(tmp_path):
    doc, blob = read_glb(glb(tmp_path / "scene.glb"))
    assert performer_animations(doc) == [1]
    times, points = positions(doc, blob, 1)
    assert len(times) == 5
    assert points["Hips"][0] == pytest.approx([0, 1, 0])
    assert points["Neck"][0] == pytest.approx([0, 1.5, 0])
    assert points["Neck"][-1] == pytest.approx([-0.5, 1, 0], abs=1e-6)
    assert points["Thigh.R"][-1] == pytest.approx([0, 1.1, 0], abs=1e-6)


def test_scores_only_the_first_animation_of_named_moves():
    rows = [
        {"name": "A", "scene": "1", "made_by": "uploaded-blend", "animation": 1, "flip": 2.0, "twist": 2.0, "direction": "backward"},
        {"name": "A", "scene": "1", "made_by": "uploaded-blend", "animation": 2, "flip": 0.0, "twist": 0.0, "direction": "none"},
        {"name": "B", "scene": "2", "made_by": "gpt-6.3-astra", "animation": 1, "flip": 1.0, "twist": 0.5, "direction": "forward"},
        {"name": "C", "scene": "3", "made_by": "gpt-6.3-astra", "animation": 1, "flip": 1.0, "twist": 0.0, "direction": "backward"},
    ]
    truth = {"A": {"flip": 2, "twist": 2, "direction": "backward"}, "B": {"flip": 1, "twist": 1, "direction": "forward"}}
    summary = scores(rows, truth)["summary"]
    assert summary["all"] == {"scenes": 2, "flip": 2, "twist": 1, "direction": 2, "flip_and_twist": 1}
    assert summary["hand_made"]["scenes"] == 1 and summary["agent"]["flip_and_twist"] == 0


def test_a_mirrored_skeleton_is_flagged_by_its_knees():
    points = motion(RIGHT, 1, 0)
    swapped = {name[:-1] + ("R" if name.endswith("L") else "L") if name[-2:] in (".L", ".R") else name: track for name, track in points.items()}
    assert counted(swapped, FPS)["knees_bend_forward"] == 0.0


@pytest.mark.parametrize("tilt", [0.3, 0.6, 0.9])
def test_a_lean_along_the_flip_axis_does_not_shrink_the_flip(tilt):
    result = counted(motion(RIGHT, 2, 3, tilt=tilt), FPS)
    assert result["flip_raw"] == pytest.approx(2.0, abs=0.05)
    assert (result["flip"], result["twist"]) == (2, 3)


def test_a_lean_that_turns_without_a_flip_stays_no_flip():
    heading = np.linspace(0, np.pi, 40)
    lean = turned(RIGHT, np.full(40, 0.5))
    result = counted(figure(turned(UP, heading) @ lean), FPS)
    assert (result["flip"], result["direction"]) == (0, "none")


def test_a_variant_of_a_scene_is_not_scored_twice():
    rows = [
        {"name": "A", "scene": "1", "made_by": "gpt-6.3-astra", "animation": 1, "variant": "Original", "flip": 0.0, "twist": 0.0, "direction": "none"},
        {"name": "A", "scene": "2", "made_by": "gpt-6.3-astra", "animation": 1, "variant": "Mesh v1", "flip": 0.0, "twist": 0.0, "direction": "none"},
    ]
    assert scores(rows, {"A": {"flip": 0, "twist": 0, "direction": "none"}})["summary"]["all"]["scenes"] == 1
