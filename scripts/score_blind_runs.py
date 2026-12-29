from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

READERS = ("gemini", "opus", "panel", "opus_votes")
PAIRS = (("panel", "gemini"), ("panel", "opus"), ("opus_votes", "gemini"), ("opus_votes", "opus"), ("opus_votes", "panel"))


def right(reading: dict, label: dict, field: str) -> bool:
    value = reading.get(field)
    return value is not None and float(value) == float(label[field])


def score(predictions: dict, labels: dict) -> dict:
    tricks = {name: label for name, label in labels.items() if label.get("trick") and name in predictions}
    twisting = [name for name, label in tricks.items() if float(label["twist"]) > 0]
    out = {"tricks": len(tricks), "twisting": len(twisting), "not_a_trick": sum(not label.get("trick") for label in labels.values()), "readers": {}, "paired_twist": {}}
    for reader in READERS:
        hits = {field: [name for name in tricks if right(predictions[name].get(reader, {}), tricks[name], field)] for field in ("flip", "twist")}
        out["readers"][reader] = {"flip": len(hits["flip"]), "twist": len(hits["twist"]), "both": len(set(hits["flip"]) & set(hits["twist"])), "twist_on_twisting": len(set(hits["twist"]) & set(twisting))}
    skeleton = [name for name in tricks if predictions[name].get("skeleton")]
    out["readers"]["skeleton"] = {"twist": sum(right(predictions[name]["skeleton"], tricks[name], "twist") for name in skeleton), "read": len(skeleton)}
    for one, other in PAIRS:
        won = [name for name in tricks if right(predictions[name].get(one, {}), tricks[name], "twist")]
        lost = [name for name in tricks if right(predictions[name].get(other, {}), tricks[name], "twist")]
        out["paired_twist"][f"{one}_vs_{other}"] = {f"{one}_only": sorted(set(won) - set(lost)), f"{other}_only": sorted(set(lost) - set(won))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    sealed = args.predictions.read_bytes()
    if hashlib.sha256(sealed).hexdigest() != args.sha256:
        raise SystemExit("the predictions are not the sealed ones")
    labels = json.loads(args.labels.read_text())["labels"]
    print(json.dumps({"all": score(json.loads(sealed), labels), "sure_only": score(json.loads(sealed), {name: label for name, label in labels.items() if label.get("sure") != "not sure"})}, indent=1))


if __name__ == "__main__":
    main()
