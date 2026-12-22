import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_blind_runs import score  # noqa: E402


def reading(gemini, opus, skeleton, panel):
    return {"gemini": {"flip": 1, "twist": gemini}, "opus": {"flip": "1", "twist": opus}, "skeleton": {"twist": skeleton}, "panel": {"flip": 1.0, "twist": panel}, "opus_votes": {"flip": 1.0, "twist": panel}}


def test_scores_pairs_and_leaves_out_what_is_not_a_trick():
    predictions = {"b01": reading(0, 2, 2, 2), "b02": reading(0, 0.5, 0, 0), "b03": reading(1, 1, 1, 1), "b04": reading(None, 0, 0, 0)}
    labels = {"b01": {"trick": True, "flip": "1", "twist": "2"}, "b02": {"trick": True, "flip": "2", "twist": "0"}, "b03": {"trick": False}, "b04": {"trick": True, "flip": "1", "twist": "0"}}
    out = score(predictions, labels)
    assert (out["tricks"], out["twisting"], out["not_a_trick"]) == (3, 1, 1)
    assert out["readers"]["panel"] == {"flip": 2, "twist": 3, "both": 2, "twist_on_twisting": 1}
    assert out["readers"]["gemini"]["twist"] == 1
    assert out["paired_twist"]["panel_vs_gemini"] == {"panel_only": ["b01", "b04"], "gemini_only": []}
    assert out["paired_twist"]["panel_vs_opus"] == {"panel_only": ["b02"], "opus_only": []}
    assert out["paired_twist"]["opus_votes_vs_panel"] == {"opus_votes_only": [], "panel_only": []}
