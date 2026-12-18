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
OWNER_FIELDS = (*ATTRIBUTES, "travel", "entry")
WORDED = ("direction", "travel", "entry")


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


def tags(entry: dict) -> set[str]:
    return {key(tag) for tag in str(entry.get("type") or "").split("/") if key(tag)}


def typed(entries: list[dict], wanted: list[str]) -> list[dict]:
    return [entry for entry in entries if {key(tag) for tag in wanted} <= tags(entry)]


def basics(entries: list[dict], wanted: list[str]) -> list[dict]:
    return sorted((entry for entry in typed(entries, wanted) if not tags(entry) & {"flip", "twist"}), key=lambda entry: entry["name"])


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


def picked(order: dict[str, list[str]], clips: Path, seen: frozenset[str] = frozenset(), start: int = 1) -> list[tuple[str, str]]:
    chosen = []
    for group in sorted(order):
        present = [slug for slug in order[group] if slug not in seen and (clips / f"{slug}.mp4").is_file()]
        chosen += [(slug, group) for slug in present[:PER_GROUP]]
    random.Random(SEED if start == 1 else f"{SEED}-{start}").shuffle(chosen)
    return chosen


def same(attribute: str, given: object, wanted: object) -> bool:
    if given is None or wanted is None:
        return False
    return str(given).lower() == str(wanted).lower() if attribute in WORDED else float(given) == float(wanted)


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


def cmd_pick(order: Path, clips: Path, out: Path, mapping: Path, seen: list[Path], start: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    used = frozenset(row["slug"] for path in seen for row in json.loads(path.read_text()).values())
    for number, (slug, group) in enumerate(picked(json.loads(order.read_text()), clips, used, start), start):
        shutil.copyfile(clips / f"{slug}.mp4", out / f"t{number:02d}.mp4")
        table[f"t{number:02d}"] = {"slug": slug, "group": group}
    mapping.write_text(json.dumps(table, indent=1))
    print(json.dumps({"picked": len(table)}))


def owner_truth(path: Path | None) -> dict[str, dict]:
    rows = json.loads(path.read_text()) if path else {}
    return {clip: {a: value for a in OWNER_FIELDS if (value := row.get("rotation" if a == "direction" else a)) not in (None, "unsure")} for clip, row in rows.items()}


def owner_scores(answers: dict[str, dict], truth: dict[str, dict]) -> dict:
    rows = {clip: {a: same(a, answers[clip][a], wanted) for a, wanted in labels.items() if answers[clip].get(a) is not None} for clip, labels in truth.items() if clip in answers}
    totals = {f"{a}_{part}": sum(row[a] if part == "ok" else 1 for row in rows.values() if a in row) for a in OWNER_FIELDS for part in ("ok", "scored")}
    return {**totals, "clips": rows}


def sorted_out(entries: list[dict], wanted: list[str]) -> tuple[list[str], list[str]]:
    known = set().union(*(tags(entry) for entry in entries))
    return [tag for tag in wanted if key(tag) in known], [tag for tag in wanted if key(tag) not in known]


def cmd_search(words: list[str], limit: int, wanted: list[str]) -> None:
    entries = catalogue()
    kept, loose = sorted_out(entries, wanted)
    for entry in ranked(typed(entries, kept), [*words, *loose], limit):
        print(" | ".join([entry["name"], entry.get("alias") or "-", entry.get("type") or "-", (entry.get("description") or "-")[:140]]))


def vocabulary(entries: list[dict], limit: int) -> list[tuple[str, int, dict]]:
    held = [(tokens(entry["name"]), entry) for entry in entries]
    counts: dict[str, int] = {}
    for words, _ in held:
        for word in words:
            counts[word] = counts.get(word, 0) + 1
    common = sorted(counts, key=lambda word: (-counts[word], word))[:limit]
    return [(word, counts[word], min((entry for words, entry in held if word in words), key=lambda entry: (len(tokens(entry["name"])), len(entry["name"])))) for word in common]


def cmd_vocabulary(limit: int) -> None:
    for word, count, entry in vocabulary(catalogue(), limit):
        print(" | ".join([word, f"{count} names", entry["name"], (entry.get("description") or "-")[:160]]))


def cmd_show(name: str) -> None:
    entry = index(catalogue()).get(key(name))
    if entry is None:
        raise SystemExit(f"no catalogue entry named {name!r}; use search to find the exact name")
    print(json.dumps({field: entry.get(field) for field in ("name", "alias", "type", "description", *STEPS)}, indent=1))
    print(json.dumps({"related": entry["explore_related"][:15]}))


def cmd_glossary(wanted: list[str]) -> None:
    for entry in basics(catalogue(), wanted):
        print(" | ".join([entry["name"], entry.get("alias") or "-", entry.get("type") or "-", entry.get("description") or "-"]))


def cmd_score(mapping: Path, runs: Path, out: Path, labels_path: Path | None = None) -> None:
    known = index(catalogue())
    labels = {clip["slug"]: clip for clip in json.loads(MANIFEST.read_text())["clips"]}
    table = json.loads(mapping.read_text())
    report = {"clips": {clip: {**item, "truth": known[key(item["slug"])]["name"], **{a: labels[item["slug"]][a] for a in ATTRIBUTES}} for clip, item in table.items()}, "readers": {}}
    owner = owner_truth(labels_path)
    answers: dict[str, dict[str, dict]] = {}
    for reader in sorted(path.name for path in runs.iterdir() if path.is_dir()):
        found = {clip: runs / reader / clip / "answer.json" for clip in {**table, **owner}}
        answers[reader] = {clip: json.loads(path.read_text()) for clip, path in found.items() if path.is_file()}
        rows = {clip: verdict(answer, known[key(table[clip]["slug"])], labels[table[clip]["slug"]], known) for clip, answer in answers[reader].items() if clip in table}
        totals = {name: sum(bool(row[name]) for row in rows.values()) for name in ("exact", "top3", "one_step", "in_catalogue", *(f"{a}_ok" for a in ATTRIBUTES))}
        groups: dict[str, dict[str, int]] = {}
        for clip, row in rows.items():
            tally = groups.setdefault(table[clip]["group"], {"clips": 0, "exact": 0, "top3": 0})
            tally["clips"], tally["exact"], tally["top3"] = tally["clips"] + 1, tally["exact"] + row["exact"], tally["top3"] + row["top3"]
        report["readers"][reader] = {"answered": len(rows), **totals, "by_group": groups, "clips": rows}
        print(reader, json.dumps({"answered": len(rows), **totals}))
        if owner:
            report["readers"][reader]["owner"] = owner_scores(answers[reader], owner)
            print(reader, "against the owner", json.dumps({name: value for name, value in report["readers"][reader]["owner"].items() if name != "clips"}))
    if "A" in answers and "B" in answers:
        report["agreement"] = agreement([(answers["A"][clip], answers["B"][clip]) for clip in table if clip in answers["A"] and clip in answers["B"]])
        print("A and B agree", json.dumps(report["agreement"]))
    out.write_text(json.dumps(report, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["sample", "pick", "search", "show", "glossary", "vocabulary", "score"])
    parser.add_argument("words", nargs="*")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--order", type=Path)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--seen", type=Path, action="append", default=[])
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--type", nargs="*", default=[])
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    if args.cmd == "sample":
        cmd_sample(args.out)
    elif args.cmd == "pick":
        cmd_pick(args.order, args.clips, args.out, args.map, args.seen, args.start)
    elif args.cmd == "search":
        cmd_search(args.words, args.limit, args.type)
    elif args.cmd == "show":
        cmd_show(" ".join(args.words))
    elif args.cmd == "vocabulary":
        cmd_vocabulary(args.limit)
    elif args.cmd == "glossary":
        cmd_glossary(args.words)
    else:
        cmd_score(args.map, args.runs, args.out, args.labels)


if __name__ == "__main__":
    main()
