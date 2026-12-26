import pytest

from core.scoring.rules import difficulty, load_ruleset, score_run


def drill(seconds: int, tricks=(), events=(), composition=(0, 0, 0), landings=0, flow=0, **extra) -> dict:
    names = ("movement", "diversity", "connections")
    return {
        "seconds": seconds,
        "tricks": [{"start_s": at, "name": name} | more for at, name, more in tricks],
        "events": [{"at_s": at, "kind": kind} | more for at, kind, more in events],
        "composition": dict(zip(names, composition)),
        "quality": {"landings": {"points": landings}, "flow": {"points": flow}},
    } | extra


def t(at: int, name: str, **more) -> tuple:
    return at, name, more


COMBO = [{"tricks": [0, 1], "value": 3.7, "split_bonus": 0.2}]

DIFFICULTY = {
    "D1": (19.7, drill(33, [t(3, "Kong vault"), t(8, "Gainer"), t(13, "Lazy vault"), t(17, "Webster", adjust=0.3), t(22, "Side flip"), t(26, "Cat leap"), t(30, "Cork")], composition=(1.5, 1.5, 1))),
    "D2": (15.9, drill(41, [t(3, "Back flip"), t(8, "Dash vault"), t(12, "Side flip"), t(17, "Back flip", variation="layout"), t(22, "Arabian"), t(27, "Side flip", variation="layout"), t(32, "Back flip"), t(37, "Reverse vault")], composition=(1, 1, 0.5))),
    "D3": (18.8, drill(36, [t(4, "Back flip"), t(4, "Side flip"), t(11, "Kong vault"), t(17, "Palm flip"), t(24, "Lazy vault"), t(30, "Arabian")], composition=(1.5, 1.5, 0.5), combos=COMBO)),
    "D4": (31.7, drill(49, [t(3, "Back flip"), t(3, "Side flip"), t(10, "Wall gainer"), t(16, "Full", adjust=-0.3), t(23, "A-twist"), t(30, "Double cork"), t(37, "Kong gainer", adjust=-0.4), t(46, "Snapu")], composition=(2, 2, 1.5), combos=COMBO)),
}

EXECUTION = {
    "E1": (42.5, 0, drill(31, events=[t(4, "back_or_side_step"), t(9, "imbalance", size=2), t(14, "stutter_step"), t(19, "near_obstacle"), t(24, "hesitation", size=2), t(28, "slip")], landings=2, flow=1.5, start_delay_s=12)),
    "E2": (32.4, 0, drill(38, events=[t(3, "imbalance", size=3), t(7, "near_obstacle", size=2), t(11, "extra_swing"), t(14, "extra_swing"), t(18, "unsafe_landing"), t(23, "stop", seconds=2), t(28, "long_run_up"), t(33, "direction_change", size=2), t(36, "fall_seated")], landings=0.5, flow=0.5, start_delay_s=8)),
    "E3": (38.9, -2, drill(17, events=[t(2, "stumble", size=2), t(5, "stutter_step", size=2), t(7, "air_control"), t(9, "one_knee"), t(11, "back_or_side_step", size=2), t(13, "stutter_step"), t(14, "slowdown"), t(16, "head_touch")], landings=1, flow=1.5, start_delay_s=15)),
    "E4": (33.4, -2, drill(50, events=[t(5, "imbalance", size=4), t(5, "back_or_side_step", size=2), t(12, "low_amplitude"), t(18, "late_anticipation", size=2), t(21, "slowdown", size=3), t(27, "stop", seconds=1), t(33, "head_hit"), t(38, "stutter_step", size=2), t(44, "hesitation"), t(47, "fall_lying")], landings=1, flow=1, start_delay_s=34)),
}


@pytest.mark.parametrize("points, run", DIFFICULTY.values(), ids=DIFFICULTY)
def test_difficulty_drill(points, run):
    sheet = score_run(run, "ffgym_2027")
    assert sheet["difficulty"]["total"] + sheet["composition"]["total"] == pytest.approx(points)


def test_drill_with_two_variations_by_the_printed_rule():
    rules = load_ruleset("ffgym_2027")
    rules["difficulty"]["repeat"] = "one_variation"
    assert difficulty(rules, DIFFICULTY["D2"][1], None)["total"] == pytest.approx(17.1 - 2.5)


@pytest.mark.parametrize("points, penalty, run", EXECUTION.values(), ids=EXECUTION)
def test_execution_drill(points, penalty, run):
    sheet = score_run(run, "ffgym_2027")
    assert sheet["execution"]["total"] == pytest.approx(points)
    assert sum(item["points"] for item in sheet["penalties"]) == penalty
