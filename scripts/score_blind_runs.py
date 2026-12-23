from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

READERS = ("gemini", "opus", "panel")


def right(reading: dict, label: dict, field: str) -> bool:
    value = reading.get(field)
    return value is not None and float(value) == float(label[field])


def score(predictions: dict, labels: dict) -> dict:
    tricks = {name: label for name, label in labels.items() if label.get("trick") and name in predictions}
    twisting = [name for name, label in tricks.items() if float(label["twist"]) > 0]
    out = {"tricks": len(tricks), "twisting": len(twisting), "not_a_trick": sum(not label.get("trick") for label in labels.values()), "readers": {}, "paired_twist": {}}
    for reader in READERS:
        hits = {field: [name for name in tricks if right(predictions[name][reader], tricks[name], field)] for field in ("flip", "twist")}
        out["readers"][reader] = {"flip": len(hits["flip"]), "twist": len(hits["twist"]), "both": len(set(hits["flip"]) & set(hits["twist"])), "twist_on_twisting": len(set(hits["twist"]) & set(twisting))}
    skeleton = [name for name in tricks if predictions[name].get("skeleton")]
    out["readers"]["skeleton"] = {"twist": sum(right(predictions[name]["skeleton"], tricks[name], "twist") for name in skeleton), "read": len(skeleton)}
    for other in ("gemini", "opus"):
        panel_only = [name for name in tricks if right(predictions[name]["panel"], tricks[name], "twist") and not right(predictions[name][other], tricks[name], "twist")]
        other_only = [name for name in tricks if right(predictions[name][other], tricks[name], "twist") and not right(predictions[name]["panel"], tricks[name], "twist")]
        out["paired_twist"][f"panel_vs_{other}"] = {"panel_only": sorted(panel_only), f"{other}_only": sorted(other_only)}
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
