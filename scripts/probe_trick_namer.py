from __future__ import annotations

import argparse
import ast
import json
import random
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOGUE = ROOT / "data/parkourtheory_detailed.json"
MANIFEST = ROOT / "data/v5_attribute_training/attribute_manifest.json"
QUEUE = ROOT / "data/labeling/retest_2026-11/queue.json"
SEED, PER_GROUP = 20261214, 4
STEPS = ("prerequisites", "subsequents")
LINKS = (*STEPS, "explore_related")
ATTRIBUTES = ("flip", "twist", "direction")


def key(text: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def tokens(text: object) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def catalogue(path: Path = CATALOGUE) -> list[dict]:
    loaded = json.loads(path.read_text())
    entries = loaded if isinstance(loaded, list) else loaded["tricks"]
    for entry in entries:
        for link in LINKS:
            raw = entry.get(link) or []
            entry[link] = ast.literal_eval(raw) if isinstance(raw, str) else raw
    return entries


def aliases(entry: dict) -> list[str]:
    return [part.strip() for part in re.split(r"[,;/]", entry.get("alias") or "") if key(part)]


def index(entries: list[dict]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for entry in entries:
        found.setdefault(key(entry["name"]), entry)
    for entry in entries:
        found.setdefault(key(str(entry.get("url", "")).rstrip("/").split("/")[-1]), entry)
    for entry in entries:
        for alias in aliases(entry):
            found.setdefault(key(alias), entry)
    return found


def found(word: str, bag: set[str]) -> bool:
    return any(token == word or (len(word) >= 4 and token.startswith(word)) for token in bag)


def ranked(entries: list[dict], words: list[str], limit: int) -> list[dict]:
    wanted = tokens(" ".join(words))
    scored = []
    for entry in entries:
        name = tokens(entry["name"])
        rest = set().union(*(tokens(entry.get(field) or "") for field in ("alias", "type", "description")))
        covered = sum(found(word, name | rest) for word in wanted)
        if covered:
            in_name = sum(found(word, name) for word in wanted)
            spare = sum(not any(found(word, {token}) for word in wanted) for token in name)
            scored.append((-covered, -in_name, spare, entry["name"], entry))
    return [item[4] for item in sorted(scored, key=lambda item: item[:4])[:limit]]


def group_of(twist: float) -> str:
    return "twist_two_plus" if twist >= 1.5 else "twist_half_or_one" if twist > 0 else "twist_none"


def drawn(entries: list[dict], manifest: Path = MANIFEST, queue: Path = QUEUE) -> dict[str, list[str]]:
    known = index(entries)
    held = {item["slug"] for item in json.loads(queue.read_text())}
    groups: dict[str, list[str]] = {}
    for clip in json.loads(manifest.read_text())["clips"]:
        if clip["slug"] not in held and key(clip["slug"]) in known:
            groups.setdefault(group_of(float(clip["twist"])), []).append(clip["slug"])
    for name in groups:
        groups[name].sort()
        random.Random(f"{SEED}-{name}").shuffle(groups[name])
    return groups


def picked(order: dict[str, list[str]], clips: Path) -> list[tuple[str, str]]:
    chosen = []
    for group in sorted(order):
        present = [slug for slug in order[group] if (clips / f"{slug}.mp4").is_file()]
        chosen += [(slug, group) for slug in present[:PER_GROUP]]
    random.Random(SEED).shuffle(chosen)
    return chosen


def same(attribute: str, given: object, wanted: object) -> bool:
    if given is None or wanted is None:
        return False
    return str(given).lower() == str(wanted).lower() if attribute == "direction" else float(given) == float(wanted)


def agreement(pairs: list[tuple[dict, dict]]) -> dict:
    counts = {"clips": len(pairs), "name": sum(key(a.get("name")) == key(b.get("name")) for a, b in pairs)}
    return {**counts, **{attribute: sum(same(attribute, a.get(attribute), b.get(attribute)) for a, b in pairs) for attribute in ATTRIBUTES}}


def verdict(answer: dict, truth: dict, labels: dict, known: dict[str, dict]) -> dict:
    named = [name for name in [answer.get("name"), *(answer.get("alternates") or [])] if name][:3]
    entries = [known.get(key(name)) for name in named]
    hits = [entry is not None and entry["name"] == truth["name"] for entry in entries]
    first = entries[0] if entries else None
    near = {key(name) for link in STEPS for name in truth[link]}
    back = {key(name) for link in STEPS for name in (first or {}).get(link, [])}
    row = {
        "answered": answer.get("name"),
        "in_catalogue": first is not None,
        "exact": bool(hits and hits[0]),
        "top3": any(hits),
        "one_step": first is not None and (key(first["name"]) in near or key(truth["name"]) in back),
    }
    for attribute in ATTRIBUTES:
        row[attribute], row[f"{attribute}_ok"] = answer.get(attribute), same(attribute, answer.get(attribute), labels.get(attribute))
    return row


def cmd_sample(out: Path) -> None:
    groups = drawn(catalogue())
    out.write_text(json.dumps(groups, indent=1))
    print(json.dumps({name: len(slugs) for name, slugs in sorted(groups.items())}))


def cmd_pick(order: Path, clips: Path, out: Path, mapping: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for number, (slug, group) in enumerate(picked(json.loads(order.read_text()), clips), 1):
        shutil.copyfile(clips / f"{slug}.mp4", out / f"t{number:02d}.mp4")
        table[f"t{number:02d}"] = {"slug": slug, "group": group}
    mapping.write_text(json.dumps(table, indent=1))
    print(json.dumps({"picked": len(table)}))


def cmd_search(words: list[str], limit: int) -> None:
    for entry in ranked(catalogue(), words, limit):
        print(" | ".join([entry["name"], entry.get("alias") or "-", entry.get("type") or "-", (entry.get("description") or "-")[:140]]))


def cmd_show(name: str) -> None:
    entry = index(catalogue()).get(key(name))
    if entry is None:
        raise SystemExit(f"no catalogue entry named {name!r}; use search to find the exact name")
    print(json.dumps({field: entry.get(field) for field in ("name", "alias", "type", "description", *STEPS)}, indent=1))
    print(json.dumps({"related": entry["explore_related"][:15]}))


def cmd_score(mapping: Path, runs: Path, out: Path) -> None:
    known = index(catalogue())
    labels = {clip["slug"]: clip for clip in json.loads(MANIFEST.read_text())["clips"]}
    table = json.loads(mapping.read_text())
    report = {"clips": {clip: {**item, "truth": known[key(item["slug"])]["name"], **{a: labels[item["slug"]][a] for a in ATTRIBUTES}} for clip, item in table.items()}, "readers": {}}
    answers: dict[str, dict[str, dict]] = {}
    for reader in sorted(path.name for path in runs.iterdir() if path.is_dir()):
        found = {clip: runs / reader / clip / "answer.json" for clip in table}
        answers[reader] = {clip: json.loads(path.read_text()) for clip, path in found.items() if path.is_file()}
        rows = {clip: verdict(answer, known[key(table[clip]["slug"])], labels[table[clip]["slug"]], known) for clip, answer in answers[reader].items()}
        totals = {name: sum(bool(row[name]) for row in rows.values()) for name in ("exact", "top3", "one_step", "in_catalogue", *(f"{a}_ok" for a in ATTRIBUTES))}
        groups: dict[str, dict[str, int]] = {}
        for clip, row in rows.items():
            tally = groups.setdefault(table[clip]["group"], {"clips": 0, "exact": 0, "top3": 0})
            tally["clips"], tally["exact"], tally["top3"] = tally["clips"] + 1, tally["exact"] + row["exact"], tally["top3"] + row["top3"]
        report["readers"][reader] = {"answered": len(rows), **totals, "by_group": groups, "clips": rows}
        print(reader, json.dumps({"answered": len(rows), **totals}))
    if "A" in answers and "B" in answers:
        report["agreement"] = agreement([(answers["A"][clip], answers["B"][clip]) for clip in table if clip in answers["A"] and clip in answers["B"]])
        print("A and B agree", json.dumps(report["agreement"]))
    out.write_text(json.dumps(report, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["sample", "pick", "search", "show", "score"])
    parser.add_argument("words", nargs="*")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--order", type=Path)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()
    if args.cmd == "sample":
        cmd_sample(args.out)
    elif args.cmd == "pick":
        cmd_pick(args.order, args.clips, args.out, args.map)
    elif args.cmd == "search":
        cmd_search(args.words, args.limit)
    elif args.cmd == "show":
        cmd_show(" ".join(args.words))
    else:
        cmd_score(args.map, args.runs, args.out)


if __name__ == "__main__":
    main()
