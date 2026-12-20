from scripts.benchmark import board, groups, judged, markdown

MANIFEST = {
    "title": "Test",
    "about": "About.",
    "clips": [
        {"id": "a", "name": "Kong Gainer Full", "truth": {"flip": 1, "twist": 1, "direction": "backward"}},
        {"id": "b", "name": "Dash Vault", "truth": {"flip": 0, "twist": 0, "direction": "none"}},
        {"id": "c", "name": "Triple Gaet Pimp", "truth": {}},
    ],
}


def test_groups_follow_the_truth_counts():
    assert groups({"flip": 1, "twist": 1}) == ["all", "one flip", "with a twist"]
    assert groups({"flip": 0, "twist": 0}) == ["all", "no flip"]
    assert groups({"flip": 3, "twist": 0}) == ["all", "two flips or more"]
    assert groups({}) == ["all"]


def test_a_name_matches_whatever_its_case_and_punctuation():
    row = judged({"name": "gainer full", "alternates": ["kong-gainer full", "x"], "flip": 1.0, "twist": "1", "direction": "Backward"}, MANIFEST["clips"][0])
    assert row == {"named": True, "exact": False, "top3": True, "flip": True, "twist": True, "direction": True}


def test_a_field_without_truth_is_not_scored_and_a_missing_answer_is_wrong():
    assert judged({"name": "Triple Gaet Pimp"}, MANIFEST["clips"][2]) == {"named": True, "exact": True, "top3": True}
    assert judged({"name": "Dash Vault", "flip": None, "twist": "?"}, MANIFEST["clips"][1])["flip"] is False


def test_the_board_counts_each_strategy_on_the_clips_it_read():
    results = {"s1": {"a": {"name": "Kong Gainer Full", "flip": 1, "twist": 0, "direction": "backward"}, "b": {"name": "Lazy Vault", "alternates": ["Dash Vault"], "flip": 0, "twist": 0, "direction": "none"}}, "s2": {"c": {"name": "Triple Gaet Pimp"}}}
    table = board(MANIFEST, results)
    assert table["s1"]["all"] == {"read": 2, "exact": 1, "top3": 2, "flip": [2, 2], "twist": [1, 2], "direction": [2, 2], "travel": [0, 0], "entry": [0, 0]}
    assert table["s1"]["with a twist"]["twist"] == [0, 1]
    assert table["s2"]["all"]["flip"] == [0, 0] and table["s2"]["all"]["exact"] == 1
    text = markdown(MANIFEST, table, {"s1": {"what": "first"}, "s2": {}})
    assert "| s1 | 2 | 1 | 2 | 2 of 2 | 1 of 2 | 2 of 2 | - | - |" in text and "| s2 | 1 | 1 | 1 | - | - | - | - | - |" in text


def test_a_strategy_that_gives_no_name_shows_no_name_score():
    table = board(MANIFEST, {"counter": {"a": {"flip": 1, "twist": 1, "direction": "backward"}}})
    assert table["counter"]["all"]["exact"] is None and table["counter"]["all"]["flip"] == [1, 1]
    assert "| counter | 1 | - | - | 1 of 1 | 1 of 1 | 1 of 1 | - | - |" in markdown(MANIFEST, table, {"counter": {}})


def test_travel_and_start_are_scored_when_the_truth_has_them():
    clip = {"id": "x", "name": "Wall cork", "truth": {"flip": 1, "twist": 1, "direction": "backward", "travel": "backward", "entry": "wall"}}
    row = judged({"name": "wall full", "flip": 1, "twist": 1, "direction": "backward", "travel": "Backward", "entry": "flat ground"}, clip)
    assert (row["travel"], row["entry"]) == (True, False)
