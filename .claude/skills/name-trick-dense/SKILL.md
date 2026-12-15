---
name: name-trick-dense
description: Variant of name-trick under test. Reads every consecutive frame of the approach and of the flight on contact sheets, in two passes, before naming the trick. Use only when the dense method is asked for by name.
---

# Name the trick in a clip, dense method

You get one video file that shows one main trick. You read the approach and then the flight on sheets of consecutive frames, describe what the body does, count the rotations, and only then pick the trick's name from the catalogue. Looking comes first: do not settle on a name before step 5, and never take a hint from the file name.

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

## 2. First pass: the approach

```
python3 scripts/probe_orientation_reader.py strip --video CLIP --out WORK/entry --first START --last END --box LEFT TOP RIGHT BOTTOM
```

Take `START` about 25 frames before your `first` (or frame 0) and `END` 3 frames after it. `strip` writes `strip_00.jpg`, `strip_01.jpg` and so on: sheets of 8 consecutive source frames, read left to right then top to bottom, each labelled with its frame number. No frame is skipped unless the window is longer than 48 frames.

Read every sheet. Write down what happens before the flight, in order: what the athlete comes from (standing, a run, a swing, a hang), every contact with an obstacle (which hand or foot, on what, at which frame), and the last contact. Note `takeoff_frame`: the last frame where anything still touches.

## 3. Second pass: the flight

```
python3 scripts/probe_orientation_reader.py strip --video CLIP --out WORK/flight --first TAKEOFF_FRAME --last LANDING --box LEFT TOP RIGHT BOTTOM
```

`LANDING` is your `last` plus 2 frames. Use a box that follows the athlete through the flight only, so the body is as large as possible. Read every tile of every sheet, in order, and keep a log with one line per source frame: which way up the body is, what faces the camera (chest, back, left side, right side), the body shape, and what touches what. This log goes in the answer. Note `landing_frame`: the first frame where the athlete touches down.

Between two consecutive frames the body turns only a little. Follow one side of the body (the chest, a shoulder, an arm) from each frame to the next instead of judging each frame alone: this is what tells one twist from two.

If the athlete is cut off or tiny, redo a pass once with a better box.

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

First write what you would call the trick in your own words (`free_name`). Then find its catalogue name.

```
python3 scripts/probe_trick_namer.py search WORDS...
python3 scripts/probe_trick_namer.py show "EXACT NAME"
```

- `search` lists catalogue entries that match the words, each with its name, other names, type and definition. Search several ways: by your free name, by its parts (`gainer full`, `wall back`, `flyaway double`), and by the take-off (`wall`, `bar`, `swing`, `castaway`).
- `show` prints one entry with its neighbours: `prerequisites` are simpler versions and `subsequents` are harder ones. Use them to check you are not one step off: a full against a double full, a tuck against a layout, one leg against two.

The definition has to fit what you saw in step 4. If it does not, go back to the frames, not to a name that sounds close. Give the best name and two alternates, all three spelled exactly as the catalogue spells them.

## 6. Write the answer

Write `WORK/answer.json`:

```json
{
  "window": [41, 62],
  "entry": "a few running steps, both hands on the top of a box, feet through between the arms",
  "box": [4, 10, 92, 84],
  "frames": ["41: last foot leaves the box, back to the camera", "42: ..."],
  "takeoff": "ground, two feet, standing, back to the direction of travel",
  "flip": 1,
  "twist": 2,
  "direction": "backward",
  "axis": "on_axis",
  "shape": "layout",
  "contacts": "none",
  "landing": "ground, feet, facing the take-off spot",
  "free_name": "back double full",
  "name": "Back Double Full",
  "alternates": ["Back Full", "Back One And A Half Full"],
  "confidence": "medium",
  "note": "one sentence on what was hard or unclear"
}
```

`flip` and `twist` are numbers of whole turns, to the nearest half. `direction` is `forward`, `backward`, `side` or `none`. `confidence` says how sure you are of the name: `high`, `medium` or `low`. Always give your best answer; do not leave a field empty because you are unsure.

`window` is `[takeoff_frame, landing_frame]`. `frames` holds one line per source frame of the flight pass, each starting with its frame number. `entry` is one sentence on the approach.
