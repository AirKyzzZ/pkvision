---
name: read-trick
description: Read one parkour or tricking clip frame by frame and report what a judge needs in fixed fields (what the trick starts from, the approach, the way the body travels, the way it rotates, flips, twists, axis, shape, landing), then the catalogue name built from those fields. Use when asked to read, judge, break down or describe a trick in a video file.
---

# Read the trick in a clip

You get one video file that shows one main trick. You report what a judge needs to know about it, field by field, and only then a name. The fields matter more than the name: a right name with a wrong twist count is a wrong reading. Looking comes first, and never take a hint from the file name.

Run every command from the repository root. `CLIP` is the video file. `WORK` is a folder you create for this clip.

## 1. Find the trick

```
python3 scripts/probe_orientation_reader.py overview --video CLIP --out WORK
```

Read `WORK/overview.jpg`. It shows 24 evenly spaced frames of the whole clip, each labelled with its source frame number, with thin lines at 25, 50 and 75 percent of the width and height. Choose:

- `first`: the last labelled frame where the athlete is still in contact before the trick (feet on the ground, hands on a bar, a foot on a wall);
- `last`: the first labelled frame where they have landed;
- a box, in percent of the full frame (left top right bottom), that holds the whole athlete through that window with a small margin.

If the clip has several movements, take the main acrobatic one and say so in the answer. If the clip does not show a trick at all (the athlete is cut off, or the camera follows someone else), say so in `note` and still fill every field with what can be seen.

## 2. Read the approach

```
python3 scripts/probe_orientation_reader.py strip --video CLIP --out WORK/entry --first START --last END --box LEFT TOP RIGHT BOTTOM
```

Take `START` about 25 frames before your `first` (or frame 0) and `END` 3 frames after it. `strip` writes `strip_00.jpg`, `strip_01.jpg` and so on: sheets of 8 consecutive source frames, read left to right then top to bottom, each labelled with its frame number.

Read every sheet and write down, in order: what the athlete comes from, every contact with an obstacle (which hand or foot, on what, at which frame), the last contact, and which way the chest faces as the last contact ends. Note `takeoff_frame`: the last frame where anything still touches.

## 3. Read the flight

```
python3 scripts/probe_orientation_reader.py crops --video CLIP --out WORK/crops --first TAKEOFF_FRAME --last LAST --box LEFT TOP RIGHT BOTTOM
```

It writes `crop_00.jpg` to `crop_23.jpg`: 24 frames in time order from take-off to landing. Read every one, in order, and keep a log with one line per frame: which way up the body is, what faces the camera (chest, back, left side, right side), the body shape, and what touches what.

Twists and contacts happen within a few frames. Run `crops` again on a narrow window, for example the 10 to 20 source frames where the body turns, into `WORK/zoom1`, and once more into `WORK/zoom2` if something is still unclear. Two close looks at most.

## 4. Fill the fields

**`entry`: what the trick starts from.** One of these, spelled exactly:

- `flat ground`: the feet leave level ground, a floor or a mat, and nothing else is used;
- `wall`: a foot or both feet push off a wall or anything used as one (a tree trunk, a pillar);
- `bar`: the athlete hangs from, swings on or stands on a bar or a rail;
- `vault or obstacle`: the hands go on an obstacle that the body then passes over or pushes away from;
- `ledge or drop`: the feet leave the edge of something clearly higher than where the athlete lands;
- `other`: none of these.

If two fit, take the last thing touched before the flight.

**`approach`: how the athlete gets there, in a few words.** Standing, a run, steps up a wall, a swing, a cast, and the set-up move if there is one (round-off, cartwheel, scoot, hurdle).

**`travel`: the way the body moves over the ground from take-off to landing**, compared with the way the chest faces as the last contact ends. One of `forward`, `backward`, `sideways`, `on the spot`. Judge it on the full frames of the overview and the strips, against something that does not move (a line on the floor, the edge of a wall, the obstacle), because the camera may follow the athlete. `on the spot` means the landing is within about half a body length of the take-off. Travel and rotation are separate: a gainer travels forward and rotates backward.

**`direction`: the way the somersault starts.** `backward` (the head goes back first), `forward`, `side`, or `none` when there is no somersault.

**`flip`: somersaults**, in whole turns to the nearest half (0, 0.5, 1, 1.5, 2). A somersault is the body turning head over heels, with the head passing under the hips. A move where the trunk stays near horizontal while it twists and the head never passes under the hips, as in a butterfly twist, has no somersault: `flip` 0 and `direction` `none`.

**`twist`: rotations about the line from head to feet**, counted the same way: one full twist is 1, a double full is 2. Count them on the body, not on the picture. Each change of the camera's view from chest to back, or back to chest, over consecutive frames is half a twist, unless the somersault alone explains it: a plain back flip filmed from the front also shows the back on the way round. Then check the count against the two ends: the way the athlete faces at take-off and at landing fixes whether the number of half twists is odd or even. Count the twist done on the ground before the feet leave only if it carries on into the air.

**`axis`:** `upright` (a twist with no somersault), `on_axis` (a clean somersault), `off_axis` (the body tilted through the rotation, as in a cork), or `side`.

**`shape`:** `tuck`, `pike`, `layout`, `open` or `mixed`.

**`contacts`:** hands or feet on a wall, a bar or an obstacle during the trick, and when.

**`landing`:** on what, on feet or hands, facing which way.

## 5. Name it from the fields

First write what you would call the trick in your own words (`free_name`), built from the fields: the entry, the direction, the counts, the shape. Then find its catalogue name.

```
python3 scripts/probe_trick_namer.py search WORDS...
python3 scripts/probe_trick_namer.py search WORDS... --type TAG
python3 scripts/probe_trick_namer.py show "EXACT NAME"
```

- `search` lists catalogue entries that match the words, each with its name, other names, type and definition. Search several ways: by your free name, by its parts, and by the entry. `--type` keeps one class of obstacle: `Wall`, `Bar`, `Vault`, `Beam`, `Pole`.
- `show` prints one entry with its neighbours: `prerequisites` are simpler versions and `subsequents` are harder ones. Use them to check you are not one step off.

The definition has to fit the fields. If it does not, go back to the frames, not to a name that sounds close. Give the best name and two alternates, all three spelled exactly as the catalogue spells them.

## 6. Write the answer

Write `WORK/answer.json`:

```json
{
  "window": [41, 90],
  "box": [4, 10, 92, 84],
  "frames": ["00: standing, back to the camera, arms down", "01: ..."],
  "entry": "flat ground",
  "approach": "run, round-off",
  "takeoff": "two feet, back to the direction of travel",
  "travel": "backward",
  "direction": "backward",
  "flip": 1,
  "twist": 2,
  "axis": "on_axis",
  "shape": "layout",
  "contacts": "none",
  "landing": "ground, feet, facing the take-off spot",
  "free_name": "round-off back double full",
  "name": "Back Double Full",
  "alternates": ["Back Full", "Back One And A Half Full"],
  "confidence": "medium",
  "note": "one sentence on what was hard or unclear"
}
```

`entry`, `travel` and `direction` take only the values listed in step 4. `flip` and `twist` are numbers of whole turns, to the nearest half. `confidence` says how sure you are of the counts: `high`, `medium` or `low`. Always give your best answer; do not leave a field empty because you are unsure.
