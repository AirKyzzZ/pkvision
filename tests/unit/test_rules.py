import pytest

from core.scoring.rules import available_rulesets, difficulty, find_trick, key, load_ruleset, score_run

FRENCH, FIG = "ffgym_2027", "fig_2026"


def run(**changes) -> dict:
    base = {
        "seconds": 40,
        "tricks": [],
        "events": [],
        "quality": {"landings": {"level": "good", "within": 1}, "flow": {"level": "good", "within": 1}},
        "composition": {"movement": 3, "connections": 3, "diversity": 3},
    }
    return base | changes


def tricks(*names: str) -> list[dict]:
    return [{"name": name, "start_s": index} for index, name in enumerate(names)]


def dropped(sheet: dict) -> dict:
    return {trick["name"]: trick["why"] for trick in sheet["difficulty"]["dropped"]}


@pytest.mark.parametrize("name", available_rulesets())
def test_every_rule_set_is_complete(name):
    rules = load_ruleset(name)
    names = [trick["name"].lower() for trick in rules["tricks"]]
    assert len(names) == len(set(names))
    assert all({"box", "rule"} <= set(rule) and ("cost" in rule or "per_second" in rule) for rule in rules["events"].values())
    assert set(rules["difficulty"]["voided_by"]) <= set(rules["events"])


@pytest.mark.parametrize("ruleset, points", [(FRENCH, 45), (FIG, 15)])
def test_clean_run_gets_all_execution_points(ruleset, points):
    assert score_run(run(), ruleset)["execution"]["total"] == points


@pytest.mark.parametrize("ruleset, name, value", [(FRENCH, "Double full", 6.5), (FRENCH, "Echap full-in", 10.1), (FRENCH, "Saut de precision", 0.5), (FIG, "Double Cork", 3.3), (FIG, "Miller", 7.5)])
def test_table_values(ruleset, name, value):
    assert find_trick(load_ruleset(ruleset), name)["value"] == value


def test_french_code_counts_five_tricks_and_fig_three():
    done = run(tricks=tricks("Webster", "Aerial", "Cork", "Double Cork", "Gainer", "Arabian"))
    assert score_run(done, FRENCH)["difficulty"]["total"] == pytest.approx(6.3 + 3.8 + 3.6 + 3.6 + 3.0)
    assert score_run(done, FIG)["difficulty"]["total"] == pytest.approx(3.3 + 2.3)


def test_fig_takes_two_tricks_from_one_category():
    done = run(tricks=tricks("Double Backflip", "Triple Cork", "Double Gainer", "Swing Gainer"))
    assert score_run(done, FIG)["difficulty"]["total"] == pytest.approx(5.5 + 5.4 + 1.3)


def test_only_the_best_variation_of_a_trick_counts():
    done = run(tricks=[{"name": "Gainer"}, {"name": "Gainer", "variation": "layout", "adjust": 0.3}, {"name": "Gainer", "variation": "pike"}])
    assert score_run(done, FRENCH)["difficulty"]["total"] == pytest.approx(3.9)
    assert score_run(done, FIG)["difficulty"]["total"] == pytest.approx(2.3)


def test_a_rule_set_can_count_one_variation_as_the_text_says():
    rules = load_ruleset(FRENCH)
    rules["difficulty"]["repeat"] = "one_variation"
    done = run(tricks=[{"name": "Gainer"}, {"name": "Gainer", "variation": "layout"}, {"name": "Gainer", "variation": "pike"}])
    assert difficulty(rules, done, None)["total"] == pytest.approx(7.2)


def test_heavy_fall_voids_the_trick_at_fig_only():
    done = run(tricks=tricks("Double Cork"), events=[{"kind": "fall_lying", "trick": 0, "at_s": 3}])
    french, fig = score_run(done, FRENCH), score_run(done, FIG)
    assert (french["difficulty"]["total"], french["execution"]["boxes"]["safety"]) == (6.3, 25)
    assert (fig["difficulty"]["total"], fig["execution"]["boxes"]["safety"]) == (0, 2)


@pytest.mark.parametrize("events, total", [
    ([{"kind": "no_feet_first"}], 0),
    ([{"kind": "fall_lying"}], 6.3),
    ([{"kind": "fall_lying"}, {"kind": "imbalance"}], 0),
    ([{"kind": "no_feet_first", "chosen": True}], 6.3),
])
def test_french_trick_is_lost_above_five_safety_points(events, total):
    done = run(tricks=tricks("Double Cork"), events=[event | {"trick": 0, "at_s": 3} for event in events])
    assert score_run(done, FRENCH)["difficulty"]["total"] == total


def test_landing_without_the_feet_empties_the_safety_box():
    done = run(events=[{"kind": "no_feet_first", "at_s": 3}, {"kind": "slip", "at_s": 5}])
    assert score_run(done, FRENCH)["execution"]["boxes"]["safety"] == 0
    assert score_run(done, FIG)["execution"]["boxes"]["safety"] == 0


def test_after_the_maximum_time_only_fig_still_judges_execution():
    done = run(seconds=50, tricks=[{"name": "Cork", "start_s": 47}], events=[{"kind": "one_knee", "at_s": 48}])
    french, fig = score_run(done, FRENCH), score_run(done, FIG)
    assert dropped(french) == dropped(fig) == {"Cork": "after the maximum time"}
    assert (french["execution"]["boxes"]["safety"], fig["execution"]["boxes"]["safety"]) == (30, 5)


def test_time_penalties():
    done = run(seconds=15, start_delay_s=40)
    assert [penalty["points"] for penalty in score_run(done, FRENCH)["penalties"]] == [-2, -2]
    assert score_run(done, FIG)["total"] is None


def test_stop_costs_a_point_a_second():
    done = run(events=[{"kind": "stop", "seconds": 7, "at_s": 3}])
    assert score_run(done, FRENCH)["execution"]["boxes"]["flow"] == 3
    assert score_run(done, FIG)["execution"]["boxes"]["flow"] == 0


def test_unknown_things_are_reported_not_hidden():
    done = run(tricks=tricks("Mystery Flip"), events=[{"kind": "low_amplitude", "at_s": 3}])
    sheet = score_run(done, FIG)
    assert dropped(sheet) == {"Mystery Flip": "not in the table, a judge must give a value"}
    assert sheet["execution"]["no_rule"] == ["low_amplitude"]


def test_a_trick_above_the_level_limit_counts_nothing():
    done = run(tricks=tricks("Cork", "Swing double gainer"))
    assert score_run(done, FRENCH, "federal_12_14")["difficulty"]["total"] == 0
    assert score_run(done, FRENCH, "performance")["difficulty"]["total"] == 3.8
    assert len(score_run(done, FRENCH, "federal_12_14")["difficulty"]["warnings"]) == 2


def test_the_level_limit_looks_at_the_table_not_at_the_raise():
    raised = run(tricks=[{"name": "Gainer", "adjust": 0.3}])
    linked = run(tricks=tricks("Back flip", "Side flip"), combos=[{"tricks": [0, 1], "value": 3.8}])
    assert score_run(raised, FRENCH, "federal_12_14")["difficulty"]["total"] == 3.9
    assert score_run(linked, FRENCH, "federal_12_14")["difficulty"]["total"] == 6.0


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="unknown rule set"):
        score_run(run(), "nope")
    with pytest.raises(ValueError, match="movement must go"):
        score_run(run(composition={"movement": 3.2, "connections": 0, "diversity": 0}), FRENCH)


@pytest.mark.parametrize("ruleset", ["ffgym_2027", "fig_2025", "fig_2026"])
def test_a_chosen_roll_costs_nothing_and_keeps_the_trick(ruleset):
    base = {"seconds": 30, "tricks": [{"name": "Double cork", "start_s": 5}], "quality": {"landings": {"points": 1}, "flow": {"points": 1}}, "composition": {"movement": 1, "connections": 1, "diversity": 1}}
    rolled = base | {"events": [{"kind": "fall_lying", "at_s": 6, "trick": 0, "chosen": True}]}
    fallen = base | {"events": [{"kind": "fall_lying", "at_s": 6, "trick": 0}]}
    assert score_run(rolled, ruleset)["total"] == score_run(base, ruleset)["total"]
    assert score_run(fallen, ruleset)["total"] < score_run(base, ruleset)["total"]


def test_the_category_limit_starts_in_2026():
    done = run(tricks=tricks("Triple Cork", "Double Cork", "Cork"))
    assert score_run(done, "fig_2025")["difficulty"]["total"] == 11.0
    assert score_run(done, FIG)["difficulty"]["total"] == 8.7


def test_2025_values_differ_from_2026():
    values = {year: {t["name"]: t["value"] for t in load_ruleset(f"fig_{year}")["tricks"]} for year in (2025, 2026)}
    assert values[2025]["Wall Gainer"] == 3.0 and values[2026]["Wall Gainer"] == 2.7
    assert "Gainer Double Cork" not in values[2025]
    changed = [name for name, value in values[2025].items() if values[2026][name] != value]
    assert len(changed) == 32


@pytest.mark.parametrize("ruleset", available_rulesets())
def test_a_name_never_points_to_two_rows(ruleset):
    rows = [(key(name), trick["name"]) for trick in load_ruleset(ruleset)["tricks"] for name in [trick["name"], *trick.get("aliases", [])]]
    owners = {}
    for name, row in rows:
        assert owners.setdefault(name, row) == row


@pytest.mark.parametrize("name, value", [("Kroc TD", 5.3), ("Caster double gainer", 8.8), ("Cast nineteen", 4.4), ("Wall gainer 360", 6.6), ("Wall gainer 360 (mur vertical)", 8.8), ("Back", 3.0), ("Swing gainer full", 4.2)])
def test_short_names_find_their_row(name, value):
    assert find_trick(load_ruleset(FRENCH), name)["value"] == value


def test_nothing_counts_after_the_crossed_arms():
    done = run(seconds=31, tricks=[{"name": "Back flip", "start_s": 33}])
    assert dropped(score_run(done, FRENCH)) == {"Back flip": "after the end of the run"}


LINKED = [{"tricks": [0, 1], "value": 3.4}]


@pytest.mark.parametrize("changes", [
    {"tricks": tricks("Back flip", "Side flip"), "events": [{"kind": "no_feet_first", "trick": 1, "at_s": 2}]},
    {"tricks": [{"name": "Back flip", "start_s": 44}, {"name": "Side flip", "start_s": 46}], "seconds": 47},
])
def test_a_link_is_not_paid_when_one_half_is_lost(changes):
    assert score_run(run(combos=LINKED, **changes), FRENCH)["difficulty"]["total"] == 3.0


def test_a_trick_inside_a_link_is_not_counted_again_alone():
    done = run(tricks=tricks("Cork", "Cork", "Cork"), combos=[{"tricks": [1, 2], "value": 4.2}])
    assert score_run(done, FRENCH)["difficulty"]["total"] == 4.2


def test_a_name_outside_the_table_can_repeat_a_row():
    done = run(tricks=[{"name": "Side flip"}, {"name": "Stall side flip", "value": 3.2, "same_as": "Side flip"}])
    assert score_run(done, FRENCH)["difficulty"]["total"] == 3.2


def test_a_crash_after_the_maximum_time_does_not_take_the_trick():
    done = run(seconds=47, tricks=[{"name": "Full", "start_s": 44}], events=[{"kind": "no_feet_first", "trick": 0, "at_s": 45.6}])
    assert score_run(done, FRENCH)["difficulty"]["total"] == 3.9


def test_fig_category_limit_also_covers_tricks_valued_by_a_judge():
    acrobatic = find_trick(load_ruleset(FIG), "Triple Cork")["category"]
    done = run(tricks=[{"name": "Triple Cork"}, {"name": "Double Backflip"}, {"name": "New trick", "value": 5.0, "category": acrobatic}])
    assert len(score_run(done, FIG)["difficulty"]["counted"]) == 2
    unknown = run(tricks=[{"name": "New trick", "value": 5.0}])
    assert score_run(unknown, FIG)["difficulty"]["warnings"]


def test_fig_raises_the_second_linked_trick():
    done = run(tricks=tricks("Backflip", "Sideflip"), combos=[{"tricks": [0, 1], "value": 9, "split_bonus": 0.2}])
    plain = run(tricks=tricks("Backflip", "Sideflip"))
    assert score_run(done, FIG)["difficulty"]["total"] == pytest.approx(score_run(plain, FIG)["difficulty"]["total"] + 0.2)
