from scripts import probe_diving_confirm as confirm


def fake_annotations():
    return {(video, dive): {"ss_no": 4 + dive % 6, "tw_no": 0} for video in (1, 2, 7, 14) for dive in range(1, 301)}


def row(true, h, c, true_twist=0.0):
    return {"true": true, "true_twist": true_twist, "H": h, "C": c, "H_frozen": h, "C_frozen": None, "H_twist": 0.0, "C_twist": None}


def test_fresh_dives_follow_the_somersault_quotas_and_avoid_the_development_set():
    ann = fake_annotations()
    used = {(1, dive) for dive in range(1, 150)}
    chosen = confirm.fresh(ann, used)
    assert chosen == confirm.fresh(ann, used) and len(chosen) == len(set(chosen)) == sum(confirm.QUOTA.values())
    assert not used & set(chosen) and all(video in confirm.pilot.VIDEOS_720P for video, _ in chosen)
    assert {ss: sum(ann[k]["ss_no"] == ss for k in chosen) for ss in confirm.QUOTA} == confirm.QUOTA


def test_an_unavailable_fresh_dive_is_replaced_within_its_somersault_count():
    ann = fake_annotations()
    chosen = confirm.fresh(ann, set())
    gone = chosen[0]
    again = confirm.fresh(ann, set(), {gone})
    assert gone not in again and len(again) == len(chosen)
    assert sum(ann[k]["ss_no"] == ann[gone]["ss_no"] for k in again) == confirm.QUOTA[ann[gone]["ss_no"]]


def test_the_development_list_holds_200_distinct_dives():
    assert len(confirm.development()) == 200


def test_unavailable_dives_merge_the_pilot_list_and_the_confirmation_list(tmp_path, monkeypatch):
    monkeypatch.setattr(confirm.pilot, "DATA", tmp_path)
    monkeypatch.setattr(confirm, "CONFIRM", tmp_path / "confirm")
    (tmp_path / "confirm").mkdir()
    assert confirm.unavailable() == set()
    (tmp_path / "unavailable.json").write_text("[[4, 11]]")
    (tmp_path / "confirm" / "unavailable.json").write_text("[[18, 9]]")
    assert confirm.unavailable() == {(4, 11), (18, 9)}


def test_verdict_thresholds():
    assert confirm.verdict(0.80) == "chain validated for somersaults"
    assert confirm.verdict(0.795) == "inconclusive" and confirm.verdict(0.60) == "inconclusive"
    assert confirm.verdict(0.595) == "chain fails"


def test_mcnemar_is_the_exact_two_sided_test_on_discordant_pairs():
    assert confirm.mcnemar(0, 0) == 1.0 and confirm.mcnemar(5, 5) == 1.0
    assert confirm.mcnemar(10, 0) == confirm.mcnemar(0, 10) == 2 / 1024
    assert abs(confirm.mcnemar(9, 1) - 22 / 1024) < 1e-12


def test_score_counts_an_unanswered_dive_as_wrong_and_compares_the_arms_on_the_same_dives():
    rows = [row(2.5, 2.5, 2.5)] * 6 + [row(3.5, 3.5, 2.5)] * 12 + [row(3.5, None, 3.5)] + [row(2.0, 2.5, None)]
    out = confirm.score(rows)
    assert out["n"] == 20 and out["constant"] == 0.65
    assert out["arms"]["H"]["exact"] == 0.9 and out["arms"]["H"]["answered"] == 19 and out["arms"]["H"]["within_half"] == 0.95
    assert out["arms"]["C"]["exact"] == 0.35 and out["arms"]["C"]["answered"] == 19
    assert out["arms"]["H"]["by_somersault"] == {"2.0": "0/1", "2.5": "6/6", "3.5": "12/13"}
    assert out["arms"]["H"]["frozen_counter_exact"] == 0.9 and out["arms"]["C"]["frozen_counter_exact"] == 0.0
    assert out["paired"]["only_H"] == 12 and out["paired"]["only_C"] == 1 and out["paired"]["gain"] == 0.55
    assert out["paired"]["skeleton_is_the_lever"] is True and out["verdict"] == "chain validated for somersaults"


def test_a_small_gain_does_not_make_the_skeleton_the_lever():
    rows = [row(2.5, 2.5, 2.5)] * 18 + [row(3.5, 3.5, 2.5)] + [row(3.5, 2.5, 2.5)]
    out = confirm.score(rows)
    assert out["paired"]["gain"] == 0.05 and out["paired"]["skeleton_is_the_lever"] is False


def test_the_interval_brackets_the_observed_share():
    low, high = confirm.wilson(176, 200)
    assert 0.82 < low < 0.88 < high < 0.93
