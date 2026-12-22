import json
from pathlib import Path

from core.scoring.competition import CompetitionScorer

TABLE = Path(__file__).resolve().parents[2] / "data" / "fig_tricks_2025.json"


def trick(name: str, score: float, **extra) -> dict:
    return {"trick_name": name, "trick_id": name, "d_score": score, "confidence": 1.0, **extra}


def test_failed_trick_does_not_count():
    run = [trick("a", 5.0, failed=True), trick("b", 3.0), trick("c", 2.0), trick("d", 1.0)]
    assert CompetitionScorer().score_run(run).final_d_score == 6.0


def test_clean_repeat_of_a_failed_trick_counts():
    run = [trick("a", 5.0, failed=True), trick("a", 5.0)]
    assert CompetitionScorer().score_run(run).final_d_score == 5.0


def test_official_2025_scores():
    scores = {t["name"]: t["score"] for c in json.loads(TABLE.read_text())["categories"].values() for t in c["tricks"]}
    official = {"Aerial": 1.4, "Swing Gainer 1080": 5.0, "Hang Gainer": 2.7, "Wall Inward Sideflip 360": 3.5, "Castaway Backflip 720": 5.8, "Looser Sideflip": 2.5}
    assert {name: scores.get(name) for name in official} == official
