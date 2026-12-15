---
name: name-trick-glossary
description: Variant of name-trick under test. Same frame reading, then the name is built from the catalogue's own vocabulary, with the base move of the approach chosen from a glossary and near names settled on the frames. Use only when the glossary method is asked for by name.
---

# Name the trick in a clip, glossary method

You get one video file that shows one main trick. You look at its frames, describe what the body does, count the rotations, and only then pick the trick's name from the catalogue. Looking comes first: do not settle on a name before step 5, and never take a hint from the file name.

Run every command from the repository root. `CLIP` is the video file. `WORK` is a folder you create for this clip.

## 1. Find the trick

```
python3 scripts/probe_orientation_reader.py overview --video CLIP --out WORK
```

Read `WORK/overview.jpg`. It shows 24 evenly spaced frames of the whole clip, each labelled with its source frame number, with thin lines at 25, 50 and 75 percent of the width and height. Choose:

- `first`: the last labelled frame where the athlete is still in contact before the trick (feet on the ground, hands on a bar, a foot on a wall);
- `last`: the first labelled frame where they have landed;
- a box, in percent of the full frame (left top right bottom), that holds the whole athlete through that window with a small margin.

If the clip has a run-up or several movements, take the main acrobatic one and say so in the answer.

## 2. Read the trick frame by frame

```
python3 scripts/probe_orientation_reader.py crops --video CLIP --out WORK/crops --first FIRST --last LAST --box LEFT TOP RIGHT BOTTOM
```

It writes `crop_00.jpg` to `crop_23.jpg`: 24 frames in time order across your window. Read every one, in order. If the athlete is cut off or tiny, redo this once with a better box.

Keep a log with one line per frame: which way up the body is, what faces the camera (chest, back, left side, right side), the body shape, and what touches what. This log goes in the answer.

## 3. Look closer where it moves fast

Twists and contacts happen within a few frames. Run `crops` again on a narrow window, for example the 10 to 20 source frames where the body turns, into `WORK/zoom1`. Do it once more into `WORK/zoom2` if something is still unclear. Two close looks at most, and in a close look you only need to read the frames that answer your question.

## 4. Break it into phases and count

**Take-off.** From what (ground, wall, bar, ledge, obstacle), with what (two feet, one foot, hands, a swing), after what (standing, a run, a step up a wall), and facing which way compared with the direction of travel.

**Flight.**

- Somersaults: rotations head over heels, counted in whole turns to the nearest half (0, 0.5, 1, 1.5, 2). The direction is the way the rotation starts: `backward` (the head goes back first), `forward`, or `side`.
- Twists: rotations about the line from head to feet, counted the same way: one full twist is 1, a double full is 2. Count them on the body, not on the picture. Each change of the camera's view from chest to back, or back to chest, over consecutive frames is half a twist, unless the somersault alone explains it: a plain back flip filmed from the front also shows the back on the way round. Then check the count against the two ends: the way the athlete faces at take-off and at landing fixes whether the number of half twists is odd or even.
- Axis: `upright` (a twist with no somersault), `on_axis` (a clean somersault), `off_axis` (the body tilted through the rotation, as in a cork or a b-twist), or `side`.
- Shape: `tuck`, `pike`, `layout`, `open` or `mixed`.

**Contacts during the trick.** Hands or feet on a wall, a bar or an obstacle, and when.

**Landing.** On what, on feet or hands, facing which way.

## 5. Name it

Write what you would call the trick in your own words (`free_name`). Then build its catalogue name in four moves.

**a. The class of obstacle.** The catalogue tags every entry with what it is done on: `Wall`, `Bar`, `Vault` (an obstacle passed with the hands), `Beam`, `Pole`, `Roll`. Pick the tag or tags that fit the approach you saw. A trick done on flat ground has none.

**b. The base move of the approach.**

```
python3 scripts/probe_trick_namer.py glossary TAG
```

It lists every move of that class that has no flip and no twist, with its definition: the vaults, the wall moves, the bar moves. Read the list and pick the one or two whose definition fits the approach frames (which hands, which feet, in what order, facing which way). This is usually the first word of the name. If you hesitate between two tags, read both lists. On flat ground skip this move.

**c. The candidates.**

```
python3 scripts/probe_trick_namer.py search --type TAG Flip Twist WORDS...
python3 scripts/probe_trick_namer.py search WORDS...
python3 scripts/probe_trick_namer.py show "EXACT NAME"
```

- `search --type` keeps only the entries that carry every tag you give (leave `Twist` out when there is none). Search with the base move and the words of the flip (`kong gainer`, `flyaway full`, `wall back`), then without `--type` by your free name.
- `show` prints one entry with its neighbours: `prerequisites` are simpler versions and `subsequents` are harder ones.

Keep up to four candidates.

**d. Settle the near names on the frames.** For each pair of candidates, write the one visible fact that separates them: a full against a double full, one hand against two, a tuck against a layout, which obstacle it lands on. Then go back to the frames and check that fact. You may run one more close look for this, into `WORK/zoom3`. A name whose definition does not fit what you saw is out, however close it sounds.

Give the best name and two alternates, all three spelled exactly as the catalogue spells them.

## 6. Write the answer

Write `WORK/answer.json`:

```json
{
  "window": [41, 90],
  "box": [4, 10, 92, 84],
  "frames": ["00: standing, back to the camera, arms down", "01: ..."],
  "takeoff": "ground, two feet, standing, back to the direction of travel",
  "flip": 1,
  "twist": 2,
  "direction": "backward",
  "axis": "on_axis",
  "shape": "layout",
  "contacts": "none",
  "landing": "ground, feet, facing the take-off spot",
  "free_name": "back double full",
  "base_move": "none",
  "settled": ["Back Full or Back Double Full: the chest comes round twice between frames 52 and 71, so two twists"],
  "name": "Back Double Full",
  "alternates": ["Back Full", "Back One And A Half Full"],
  "confidence": "medium",
  "note": "one sentence on what was hard or unclear"
}
```

`flip` and `twist` are numbers of whole turns, to the nearest half. `direction` is `forward`, `backward`, `side` or `none`. `confidence` says how sure you are of the name: `high`, `medium` or `low`. Always give your best answer; do not leave a field empty because you are unsure.

`base_move` is the glossary entry you chose in 5b, or `none`. `settled` lists the facts you checked in 5d.
