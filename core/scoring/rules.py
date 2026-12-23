from __future__ import annotations

import json
import re
import unicodedata
from itertools import product
from pathlib import Path

RULESETS = Path(__file__).resolve().parents[2] / "data" / "rulesets"
LEVELS = ("poor", "medium", "good")


def available_rulesets() -> list[str]:
    return sorted(path.stem for path in RULESETS.glob("*.json"))


def load_ruleset(name: str) -> dict:
    if name not in available_rulesets():
        raise ValueError(f"unknown rule set {name!r}, choose from {available_rulesets()}")
    return json.loads((RULESETS / f"{name}.json").read_text())


def key(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", plain.lower())


def find_trick(rules: dict, name: str) -> dict | None:
    wanted = key(name)
    for trick in rules["tricks"]:
        if key(trick["name"]) == wanted:
            return trick
    for trick in rules["tricks"]:
        if wanted in (key(alias) for alias in trick.get("aliases", [])):
            return trick
    return None


def cost(rule: dict, event: dict) -> float:
    if "per_second" in rule:
        return min(rule["per_second"] * event.get("seconds", 1), rule.get("max", float("inf")))
    size = event.get("size", 1)
    if size < 1:
        raise ValueError(f"event size starts at 1, got {size}")
    return rule["cost"][min(size, len(rule["cost"])) - 1]


def execution(rules: dict, run: dict) -> dict:
    late = rules["time"]["max_s"]
    left = {"safety": float(rules["execution"]["safety"]), "flow": float(rules["execution"]["flow"])}
    faults, no_rule = [], []
    for event in run.get("events", []):
        if event.get("chosen"):
            continue
        if event.get("at_s", 0) > late and not rules["time"]["execution_after_max"]:
            continue
        rule = rules["events"].get(event["kind"])
        if rule is None:
            no_rule.append(event["kind"])
            continue
        points = cost(rule, event)
        left[rule["box"]] -= points
        faults.append({"at_s": event.get("at_s"), "kind": event["kind"], "rule": rule["rule"], "points": -points} | ({"reading": rule["reading"]} if "reading" in rule else {}))
    boxes = {box: round(max(0.0, points), 2) for box, points in left.items()}
    for box, field in (("landing_quality", "landings"), ("flow_quality", "flow")):
        boxes[box] = quality(rules["execution"][box], run["quality"][field])
    return {"boxes": boxes, "total": round(sum(boxes.values()), 2), "faults": faults, "no_rule": no_rule}


def quality(bands: dict, rating: dict) -> float:
    if "points" in rating:
        if not 0 <= rating["points"] <= bands["good"][1]:
            raise ValueError(f"quality points must go from 0 to {bands['good'][1]}, got {rating['points']}")
        return rating["points"]
    if rating["level"] not in LEVELS:
        raise ValueError(f"quality level must be one of {LEVELS}, got {rating['level']!r}")
    low, high = bands[rating["level"]]
    steps = round((high - low) * rating.get("within", 0.5) / bands["step"] + 1e-9)
    return round(low + steps * bands["step"], 2)


def difficulty(rules: dict, run: dict, level: str | None) -> dict:
    combos = run.get("combos", []) if rules["difficulty"]["combo"] == "one_trick_or_split" else []
    sheets = []
    for joined in product((True, False), repeat=len(combos)):
        tricks = [dict(trick) for trick in run["tricks"]]
        for combo, as_one in zip(combos, joined):
            first, second = combo["tricks"]
            if as_one:
                tricks[first] |= {"name": f"{tricks[first]['name']} + {tricks[second]['name']}", "value": combo["value"], "adjust": 0}
                tricks[second]["part_of_combo"] = True
            else:
                tricks[second]["adjust"] = tricks[second].get("adjust", 0) + combo.get("split_bonus", 0)
        sheets.append(best_tricks(rules, run | {"tricks": tricks}, level))
    return max(sheets, key=lambda sheet: sheet["total"])


def voided_tricks(rules: dict, run: dict) -> set[int]:
    rule, voided, lost = rules["difficulty"], set(), {}
    for event in run.get("events", []):
        if "trick" not in event or event.get("chosen"):
            continue
        if event["kind"] in rule["voided_by"]:
            voided.add(event["trick"])
        entry = rules["events"].get(event["kind"])
        if entry and entry["box"] == "safety":
            lost[event["trick"]] = lost.get(event["trick"], 0) + cost(entry, event)
    limit = rule.get("voided_above_safety")
    return voided if limit is None else voided | {trick for trick, points in lost.items() if round(points, 2) > limit}


def best_tricks(rules: dict, run: dict, level: str | None) -> dict:
    rule, limits = rules["difficulty"], rules["levels"][level] if level else {}
    voided = voided_tricks(rules, run)
    valued, dropped, warnings = [], [], []
    for index, trick in enumerate(run["tricks"]):
        if trick.get("part_of_combo"):
            continue
        entry = find_trick(rules, trick["name"])
        if index in voided:
            dropped.append({"name": trick["name"], "why": "failed"})
            continue
        if trick.get("start_s", 0) > rules["time"]["max_s"]:
            dropped.append({"name": trick["name"], "why": "after the maximum time"})
            continue
        if entry is None and "value" not in trick:
            dropped.append({"name": trick["name"], "why": "not in the table, a judge must give a value"})
            continue
        base = entry["value"] if entry else trick["value"]
        if limits and (base > limits["max_value"] or entry and entry["name"] in limits.get("not_allowed", [])):
            warnings.append(f"{trick['name']} is above the limit of this level")
        name = entry["name"] if entry else trick["name"]
        valued.append({"name": name, "base": base, "adjust": trick.get("adjust", 0), "value": round(max(0, base + trick.get("adjust", 0)), 2), "category": entry.get("category") if entry else None, "variation": trick.get("variation"), "start_s": trick.get("start_s")})
    counted, varied = [], False
    for trick in sorted(valued, key=lambda item: -item["value"]):
        same = [other for other in counted if key(other["name"]) == key(trick["name"])]
        if same:
            allowed = rule["repeat"] == "one_variation" and not varied and trick["variation"] not in [other["variation"] for other in same]
            if not allowed:
                dropped.append({"name": trick["name"], "why": "repeated"})
                continue
        in_category = sum(other["category"] == trick["category"] for other in counted)
        if len(counted) == rule["count"]:
            dropped.append({"name": trick["name"], "why": f"not among the best {rule['count']}"})
        elif rule["max_per_category"] and trick["category"] and in_category >= rule["max_per_category"]:
            dropped.append({"name": trick["name"], "why": f"already {rule['max_per_category']} from {trick['category']}"})
        else:
            varied = varied or bool(same)
            counted.append(trick)
    return {"counted": counted, "dropped": dropped, "warnings": warnings, "total": round(sum(trick["value"] for trick in counted), 2)}


def composition(rules: dict, run: dict) -> dict:
    rule = rules["composition"]
    if rule is None:
        return {"boxes": {}, "total": 0.0}
    boxes = {}
    for criterion in rule["criteria"]:
        points = run["composition"][criterion]
        if not 0 <= points <= rule["max_each"] or points % rule["step"]:
            raise ValueError(f"{criterion} must go from 0 to {rule['max_each']} by {rule['step']}, got {points}")
        boxes[criterion] = points
    return {"boxes": boxes, "total": round(sum(boxes.values()), 2)}


def penalties(rules: dict, run: dict) -> list[dict]:
    time, found = rules["time"], []
    if run["seconds"] < time["min_s"]:
        found.append({"why": f"run under {time['min_s']} s", "points": -time["short_penalty"]})
    if time["late_start"] and run.get("start_delay_s", 0) > time["late_start"]["after_s"]:
        found.append({"why": f"more than {time['late_start']['after_s']} s to start", "points": -time["late_start"]["penalty"]})
    return found


def score_run(run: dict, ruleset: str, level: str | None = None) -> dict:
    rules = load_ruleset(ruleset)
    if level and level not in rules["levels"]:
        raise ValueError(f"unknown level {level!r} for {ruleset}, choose from {sorted(rules['levels'])}")
    if run.get("start_delay_s", 0) > rules["time"]["no_start_after_s"]:
        return {"ruleset": rules["name"], "total": None, "status": "did not start in time"}
    sheet = {"ruleset": rules["name"], "status": "scored", "difficulty": difficulty(rules, run, level), "composition": composition(rules, run), "execution": execution(rules, run), "penalties": penalties(rules, run)}
    parts = [sheet[box]["total"] for box in ("difficulty", "composition", "execution")] + [penalty["points"] for penalty in sheet["penalties"]]
    return sheet | {"total": round(sum(parts), 2)}
