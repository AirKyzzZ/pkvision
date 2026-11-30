from scripts import probe_diving_confirm as confirm


def fake_annotations():
    return {(video, dive): {"ss_no": 4 + dive % 6, "tw_no": 0} for video in (1, 2, 7, 14) for dive in range(1, 301)}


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
