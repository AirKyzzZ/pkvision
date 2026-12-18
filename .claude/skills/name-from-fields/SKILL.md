---
name: name-from-fields
description: Find the catalogue name of a trick from a written reading of it (what it starts from, the approach, the rotation, flips, twists, shape, contacts, landing, and a frame by frame log), with no video. Use when a trick has already been read and only the name is missing.
---

# Name a trick from its reading

You get a reading of one trick: a JSON file with what the trick starts from, the take-off, the counts, the shape, the contacts, the landing and a log of the frames. You do not see the video. Your job is the name the catalogue gives to exactly this movement.

Run every command from the repository root.

## 1. Learn the words of the catalogue

```
python3 scripts/probe_trick_namer.py vocabulary --limit 80
```

It lists the 80 most common words in the catalogue's names, each with the simplest entry that carries it and that entry's definition. Read it once. It tells you what `Full`, `Gainer`, `Inward`, `Palm`, `Pimp`, `Castaway`, `Flyaway`, `Kong`, `Arabian`, `Layout` and the rest mean here, which is not always what they mean elsewhere.

How names are put together:

- **Order of the movement.** What the trick starts from comes first, then the flip, then the twist, then the landing: `Gargoyle Gainer Full`, `Back Flip Precision`.
- **Twists.** `Half` is half a twist, `Full` one, `Double Full` two, on top of the flip named before it.
- **Several flips.** Two flips of the same kind are `Double ...` (`Double Flyaway`, `Triple Side Flip`). Two flips that differ in shape or twist are `X-In Y-Out`: X describes the first flip, Y the second (`Back Full-In Back-Out` is a full twisting back flip then a back tuck).
- **Travel.** A back flip that travels forward is a `Gainer`, not a `Back Flip`. A side flip turning against the travel is `Inward`.
- **What it starts from.** A step, a hand or both feet on a wall, a hand on top of an obstacle, a vault, a swing, a cast, a hang: each has its own word, and the word changes the name even when the flip is the same.

## 2. Break the reading into parts

Write four lines: what the trick starts from and how (the class of obstacle and the exact contact: which hand or foot, on what, how many steps), the flips (how many, which way, which shape for each), the twists (how many, in which flip), the landing.

## 3. Find the candidates

```
python3 scripts/probe_trick_namer.py glossary TAG
python3 scripts/probe_trick_namer.py search WORDS... --type TAG Flip
python3 scripts/probe_trick_namer.py search WORDS...
python3 scripts/probe_trick_namer.py show "EXACT NAME"
```

- `glossary TAG` lists the moves of one class (`Wall`, `Bar`, `Vault`, `Beam`, `Pole`, `Roll`) that have no flip: the ways a trick can start from that obstacle. Pick the one the take-off describes.
- `search` finds entries by words. `--type` keeps the entries that carry every tag given (`Wall`, `Bar`, `Vault`, `Beam`, `Flip`, `Twist`). Search with the starting move and the flip, then with the flip alone.
- `show` prints one entry with its `prerequisites` (simpler versions) and `subsequents` (harder ones).

Build the name you expect from your four lines and look it up with `show`. Then collect up to six candidates: that name if it exists, its neighbours, and what the searches return.

## 4. Settle it

For each candidate, write the one thing its definition requires that the others do not (a second flip, half a twist more, one hand and not two, a step on the wall), and whether the reading says it. Keep the candidate whose every requirement is in the reading. If the reading does not say enough to split two candidates, keep the simpler one and say what is missing.

## 5. Write the answer

Write the file you were asked for:

```json
{
  "parts": ["flat ground, two feet, after a round-off", "one back flip, laid out", "one twist", "ground, feet"],
  "name": "Back Full",
  "alternates": ["Back Layout", "Back Double Full"],
  "decided_by": "nothing but the floor is touched; the back shows once between take-off and landing; one flip only",
  "confidence": "medium"
}
```

`name` and the two `alternates` are spelled exactly as the catalogue spells them. Always give your best answer.
