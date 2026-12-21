from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FIELDS = ("flip", "twist", "direction", "travel", "entry")
WORDED = ("direction", "travel", "entry")
GROUPS = ("all", "no flip", "one flip", "two flips or more", "with a twist")


def key(text: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def groups(truth: dict) -> list[str]:
    found = ["all"]
    if "flip" in truth:
        flips = float(truth["flip"])
        found.append("no flip" if flips == 0 else ("one flip" if flips <= 1.5 else "two flips or more"))
        if float(truth.get("twist") or 0) > 0:
            found.append("with a twist")
    return found


def same(field: str, given: object, wanted: object) -> bool:
    if given is None:
        return False
    if field in WORDED:
        return str(given).lower() == str(wanted).lower()
    try:
        return float(given) == float(wanted)
    except (TypeError, ValueError):
        return False


def judged(answer: dict, clip: dict) -> dict:
    names = [name for name in [answer.get("name"), *(answer.get("alternates") or [])] if name][:3]
    hits = [key(name) == key(clip["name"]) for name in names]
    row = {"named": bool(names), "exact": bool(hits and hits[0]), "top3": any(hits)}
    for field in FIELDS:
        if field in clip["truth"]:
            row[field] = same(field, answer.get(field), clip["truth"][field])
    return row


def board(manifest: dict, results: dict[str, dict]) -> dict:
    table = {}
    for strategy, answers in results.items():
        rows = {clip["id"]: {**judged(answers[clip["id"]], clip), "groups": groups(clip["truth"])} for clip in manifest["clips"] if clip["id"] in answers}
        table[strategy] = {}
        for group in GROUPS:
            held = [row for row in rows.values() if group in row["groups"]]
            named = any(row["named"] for row in held)
            line = {"read": len(held), "exact": sum(row["exact"] for row in held) if named else None, "top3": sum(row["top3"] for row in held) if named else None}
            for field in FIELDS:
                scored = [row[field] for row in held if field in row] if any(field in answer for answer in answers.values()) else []
                line[field] = [sum(scored), len(scored)]
            table[strategy][group] = line
    return table


def markdown(manifest: dict, table: dict, notes: dict[str, dict]) -> str:
    total = len(manifest["clips"])
    part = lambda pair: f"{pair[0]} of {pair[1]}" if pair[1] else "-"
    lines = [f"# {manifest['title']}", "", manifest["about"], "", f"{total} clips. A strategy is scored on the clips it read; compare two strategies only where they read the same clips.", ""]
    for group in GROUPS:
        lines += [f"## {group.capitalize()}", "", "| Strategy | Clips read | Exact name | Name in its three | Flips | Twists | Rotation | Travel | Start |", "|---|---|---|---|---|---|---|---|---|"]
        for strategy, row in table.items():
            line = row[group]
            if line["read"]:
                lines.append(f"| {strategy} | {line['read']} | {'-' if line['exact'] is None else line['exact']} | {'-' if line['top3'] is None else line['top3']} | {part(line['flip'])} | {part(line['twist'])} | {part(line['direction'])} | {part(line['travel'])} | {part(line['entry'])} |")
        lines.append("")
    lines += ["## Strategies", ""] + [f"- **{strategy}:** {note.get('what', '')} {note.get('cost', '')}".rstrip() for strategy, note in notes.items()]
    return "\n".join(lines) + "\n"


def load(bench: Path) -> tuple[dict, dict[str, dict], dict[str, dict]]:
    manifest = json.loads((bench / "manifest.json").read_text())
    results, notes = {}, {}
    for folder in sorted(path for path in (bench / "results").iterdir() if path.is_dir()):
        results[folder.name] = json.loads((folder / "answers.json").read_text())
        notes[folder.name] = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").is_file() else {}
    return manifest, results, notes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=Path, required=True)
    args = parser.parse_args()
    manifest, results, notes = load(args.bench)
    table = board(manifest, results)
    (args.bench / "leaderboard.json").write_text(json.dumps(table, indent=1) + "\n")
    (args.bench / "LEADERBOARD.md").write_text(markdown(manifest, table, notes))
    for strategy, row in table.items():
        print(strategy, row["all"])


if __name__ == "__main__":
    main()
