import json

import pytest

from scripts import probe_trick_namer as namer


def entry(name: str, alias: str = "", kind: str = "Flip", text: str = "", before: str = "[]", after: str = "[]") -> dict:
    tail = name.lower().replace(" ", "_").replace("-", "_")
    return {"name": name, "alias": alias, "url": f"https://example.test/move/{tail}", "type": kind, "description": text, "prerequisites": before, "subsequents": after, "explore_related": "[]"}


RAW = [
    entry("Back Flip", alias="Back Tuck, Backflip", text="A backward somersault.", after="['BACK FULL']"),
    entry("Back Tuck", text="A tucked back somersault from standing."),
    entry("Back Full", kind="Flip/Twist", text="A full twisting Back Flip.", before="['BACK FLIP']", after="['BACK DOUBLE FULL']"),
    entry("Back Double Full", kind="Flip/Twist", text="A double twisting Back Flip.", before="['BACK FULL']"),
    entry("Flyaway Full Double Leg Twist-In Back-Out", alias="Bar Gainer Full Double Leg Twist", kind="Bar/Flip/Twist", text="Flyaway set into a double."),
    entry("Wall Corkscrew", kind="Wall/Flip/Twist", text="An off axis twist from a wall."),
]


@pytest.fixture
def entries(tmp_path):
    path = tmp_path / "catalogue.json"
    path.write_text(json.dumps(RAW))
    return namer.catalogue(path)


def test_key_ignores_case_and_punctuation():
    assert namer.key("Back Double Full-In  Back-Out") == "back_double_full_in_back_out"


def test_catalogue_turns_link_strings_into_lists(entries):
    assert entries[2]["prerequisites"] == ["BACK FLIP"]
    assert entries[2]["subsequents"] == ["BACK DOUBLE FULL"]


def test_a_name_wins_over_another_entry_alias(entries):
    known = namer.index(entries)
    assert known["back_tuck"]["name"] == "Back Tuck"
    assert known["backflip"]["name"] == "Back Flip"
    assert known["back_double_full"]["name"] == "Back Double Full"


def test_search_puts_the_shortest_full_match_first(entries):
    assert [e["name"] for e in namer.ranked(entries, ["back", "double", "full"], 2)] == ["Back Double Full", "Flyaway Full Double Leg Twist-In Back-Out"]


def test_search_matches_the_start_of_a_longer_word(entries):
    assert [e["name"] for e in namer.ranked(entries, ["cork"], 5)] == ["Wall Corkscrew"]


def test_groups_follow_the_twist_label():
    assert [namer.group_of(t) for t in (0, 0.5, 1, 1.5, 3)] == ["twist_none", "twist_half_or_one", "twist_half_or_one", "twist_two_plus", "twist_two_plus"]


def test_draw_leaves_out_the_queue_and_unnamed_clips(entries, tmp_path):
    manifest, queue = tmp_path / "manifest.json", tmp_path / "queue.json"
    slugs = ["back_flip", "back_tuck", "back_full", "back_double_full", "not_in_catalogue"]
    manifest.write_text(json.dumps({"clips": [{"slug": s, "twist": 2.0 if "double" in s else 1.0 if "full" in s else 0.0} for s in slugs]}))
    queue.write_text(json.dumps([{"slug": "back_tuck"}]))
    groups = namer.drawn(entries, manifest, queue)
    assert groups == namer.drawn(entries, manifest, queue)
    assert {name: sorted(found) for name, found in groups.items()} == {"twist_none": ["back_flip"], "twist_half_or_one": ["back_full"], "twist_two_plus": ["back_double_full"]}


def test_pick_copies_present_clips_under_neutral_names(tmp_path):
    clips, out, order, mapping = tmp_path / "clips", tmp_path / "out", tmp_path / "order.json", tmp_path / "map.json"
    clips.mkdir()
    for slug in ("a", "c", "d", "e", "f", "g"):
        (clips / f"{slug}.mp4").write_bytes(slug.encode())
    order.write_text(json.dumps({"twist_none": ["a", "b", "c", "d", "e", "f"], "twist_two_plus": ["g"]}))
    namer.cmd_pick(order, clips, out, mapping, [], 1)
    table = json.loads(mapping.read_text())
    assert sorted(item["slug"] for item in table.values()) == ["a", "c", "d", "e", "g"]
    assert sorted(path.name for path in out.iterdir()) == [f"t{n:02d}.mp4" for n in range(1, 6)]
    assert all((out / f"{name}.mp4").read_bytes() == item["slug"].encode() for name, item in table.items())


def test_second_pick_skips_seen_clips_and_continues_the_numbering(tmp_path):
    clips, order, first, second = tmp_path / "clips", tmp_path / "order.json", tmp_path / "first.json", tmp_path / "second.json"
    clips.mkdir()
    slugs = [f"s{n:02d}" for n in range(12)]
    for slug in slugs:
        (clips / f"{slug}.mp4").write_bytes(slug.encode())
    order.write_text(json.dumps({"twist_none": slugs}))
    namer.cmd_pick(order, clips, tmp_path / "one", first, [], 1)
    namer.cmd_pick(order, clips, tmp_path / "two", second, [first], 5)
    earlier, later = json.loads(first.read_text()), json.loads(second.read_text())
    assert sorted(item["slug"] for item in earlier.values()) == slugs[:4]
    assert sorted(item["slug"] for item in later.values()) == slugs[4:8]
    assert sorted(later) == ["t05", "t06", "t07", "t08"]


def test_verdict_scores_name_alias_alternates_and_neighbours(entries):
    known = namer.index(entries)
    truth, labels = known["back_full"], {"flip": "1.0", "twist": 1, "direction": "backward"}
    exact = namer.verdict({"name": "back full", "flip": 1, "twist": 1.0, "direction": "Backward"}, truth, labels, known)
    assert exact["exact"] and exact["top3"] and exact["flip_ok"] and exact["twist_ok"] and exact["direction_ok"]
    near = namer.verdict({"name": "Back Double Full", "alternates": ["Back Full"], "flip": 1, "twist": 2, "direction": "backward"}, truth, labels, known)
    assert not near["exact"] and near["top3"] and near["one_step"] and not near["twist_ok"]
    alias = namer.verdict({"name": "Backflip"}, known["back_flip"], labels, known)
    assert alias["exact"] and not alias["flip_ok"]
    unknown = namer.verdict({"name": "Something Else", "flip": 1, "twist": 1, "direction": "forward"}, truth, labels, known)
    assert not unknown["in_catalogue"] and not unknown["top3"] and not unknown["one_step"] and not unknown["direction_ok"]


def test_agreement_compares_names_and_counts():
    pairs = [({"name": "Back Full", "flip": 1, "twist": 1.0, "direction": "backward"}, {"name": "back full", "flip": 1.0, "twist": 2, "direction": "Backward"}), ({"name": "Back Flip", "flip": 1}, {"name": "Back Tuck", "flip": None})]
    assert namer.agreement(pairs) == {"clips": 2, "name": 1, "flip": 1, "twist": 0, "direction": 1}


def test_typed_keeps_entries_that_hold_every_wanted_tag(entries):
    assert [item["name"] for item in namer.typed(entries, ["Flip", "twist"])] == ["Back Full", "Back Double Full", "Flyaway Full Double Leg Twist-In Back-Out", "Wall Corkscrew"]
    assert [item["name"] for item in namer.typed(entries, ["Bar"])] == ["Flyaway Full Double Leg Twist-In Back-Out"]
    assert len(namer.typed(entries, [])) == len(entries)


def test_basics_lists_moves_of_a_class_without_flip_or_twist(tmp_path):
    path = tmp_path / "catalogue.json"
    path.write_text(json.dumps([entry("Kong Vault", kind="Vault"), entry("Dash Vault", kind="Vault/Wall"), entry("Kong Gainer", kind="Vault/Flip"), entry("Wall Run", kind="Wall")]))
    assert [item["name"] for item in namer.basics(namer.catalogue(path), ["vault"])] == ["Dash Vault", "Kong Vault"]


def test_owner_scores_count_only_what_the_owner_labelled(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"o1": {"flip": 1, "twist": 2, "direction": "forward", "rotation": "backward", "done": True}, "t13": {"flip": "unsure", "twist": 0.5, "direction": "side", "name": "x"}, "t14": {"flip": 1}}))
    truth = namer.owner_truth(path)
    assert truth == {"o1": {"flip": 1, "twist": 2, "direction": "backward"}, "t13": {"twist": 0.5}, "t14": {"flip": 1}}
    answers = {"o1": {"flip": 1.0, "twist": 1, "direction": "Backward"}, "t13": {"flip": 1, "twist": 0.5, "direction": "side"}}
    scores = namer.owner_scores(answers, truth)
    assert {name: value for name, value in scores.items() if name != "clips"} == {"flip_ok": 1, "flip_scored": 1, "twist_ok": 1, "twist_scored": 2, "direction_ok": 1, "direction_scored": 1, "travel_ok": 0, "travel_scored": 0, "entry_ok": 0, "entry_scored": 0}
    assert namer.owner_truth(None) == {}


def test_owner_scores_cover_travel_and_entry_only_where_the_reader_gave_them(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"o1": {"flip": 1, "twist": 0, "rotation": "backward", "travel": "forward", "entry": "flat ground"}, "o2": {"flip": 1, "twist": 1, "rotation": "unsure", "travel": "on the spot", "entry": "wall"}}))
    truth = namer.owner_truth(path)
    assert truth["o1"] == {"flip": 1, "twist": 0, "direction": "backward", "travel": "forward", "entry": "flat ground"}
    assert "direction" not in truth["o2"]
    answers = {"o1": {"flip": 1, "twist": 0, "direction": "backward", "travel": "Forward", "entry": "ledge or drop"}, "o2": {"flip": 1, "twist": 1, "direction": "side"}}
    scores = namer.owner_scores(answers, truth)
    assert (scores["travel_ok"], scores["travel_scored"], scores["entry_ok"], scores["entry_scored"]) == (1, 1, 0, 1)
    assert scores["clips"]["o2"] == {"flip": True, "twist": True}


def test_words_given_after_the_tags_are_searched_and_not_taken_for_tags(entries):
    assert namer.sorted_out(entries, ["Bar", "Flip", "flyaway", "full"]) == (["Bar", "Flip"], ["flyaway", "full"])
    assert namer.sorted_out(entries, []) == ([], [])


def test_vocabulary_gives_each_common_word_with_its_simplest_entry(entries):
    rows = namer.vocabulary(entries, 3)
    assert [word for word, _, _ in rows][0] == "back"
    word, count, entry = next(row for row in rows if row[0] == "full")
    assert count >= 2 and entry["name"] == "Back Full"
