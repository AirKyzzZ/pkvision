# Describing the torso frame by frame against asking for the count: results (2026-12-14)

Question: `questions/2026-12-14-orientation-reader.md`. **Smoke test, no decision weight:** five clips of the owner, two with a twist. Numbers, raw readings and answers: `2026-12-14-orientation-reader.json`. No paid API and nothing on the PC; about 880,000 tokens of the owner's Claude subscription over four reader runs.

## Correction after the owner's answer (2026-12-14)

The owner confirmed that his double cork has two twists and added that it is not really a full flip. The flip count of that clip was scored against 1 in the first version of this page; it is now left unscored for every reader. Twist and direction scores do not change, and neither does the answer below.

## Answer

**No.** Describing the torso on every frame and counting by code did not beat asking the reader for the count. It was worse on flips and no better on twists. By the rule written beforehand, the idea is dropped in this form.

The surprise is on the other arm: the direct reader, given 24 crops of the trick window, was right on every scored flip, every direction and 9 of 10 twist counts.

| Reader | Flips exact | Twists exact | Twists within half | Direction |
|---|---|---|---|---|
| D1, direct | 4 of 4 | 4 of 5 | 4 of 5 | 5 of 5 |
| D2, direct | 4 of 4 | 5 of 5 | 5 of 5 | 5 of 5 |
| S1, described | 3 of 4 | 4 of 5 | 5 of 5 | 3 of 5 |
| S2, described | 3 of 4 | 3 of 5 | 4 of 5 | 4 of 5 |

Flips and twists read, per clip:

| Clip, truth | D1 | D2 | S1 | S2 |
|---|---|---|---|---|
| backflip, 1 and 0 | 1 and 0 | 1 and 0 | 1 and 0 | 1 and 0 |
| frontflip, 1 and 0 | 1 and 0 | 1 and 0 | 1 and 0 | 1 and 0 |
| gainer, 1 and 0 | 1 and 0 | 1 and 0 | 1 and 0 | 1 and 0 |
| back_double_full, 1 and 2 | 1 and 1 | 1 and 2 | 0.5 and 2 | 0.5 and 0.5 |
| double_cork, under 1 and 2 | 1 and 2 | 1 and 2 | 0.5 and 2.5 | 0.5 and 1.5 |

The double cork's flip count is not scored: the owner says it is not really a full flip, and no number was agreed. Both direct readers wrote 1 for it; the described readings gave 255 and 209 degrees of somersault.

## Against what was written before

- **H1 is not met.** It asked both described readers to get both twisting clips within half a twist. S1 does (2 and 2.5), S2 reads half a twist on the double full.
- **No twist was invented on the plain flips,** by either described reader. The prediction of one false half twist was wrong.
- **Predicted for D:** flips 5 of 5, twists 3 or 4 of 5, the double cork read by neither. Measured: flips 4 of the 4 scored, twists 4 and 5 of 5, the double cork's twists read by both.
- **Predicted for S:** flips 4 of 5, twists 3 of 5. Measured: flips 3 of the 4 scored, twists 4 and 3 of 5.
- The overall prediction, that S would not beat D, held.

## What went wrong in the described arm

- **The flip count is cut by the rounding on the double full.** Between leaving the ground and touching it again the spine swept 206 and 217 degrees there, and 270 to 345 on the plain flips. The athlete leaves leaning back and lands bent forward, so the torso turns less than a full circle inside the window. Rounding to the nearest half turn then gives 0.5. This is a fault of the counting rule, fixed before the test, not of the readings. On the double cork the same rule also gives 0.5, which the owner's remark no longer lets me call an error.
- **The side readings do not repeat between readers on the hardest clip.** On the double full S1 saw the chest and the back come round twice (686 degrees); S2 saw the left side nearly all the way (94 degrees). Same frames, slightly different boxes. S2 reported a backlit athlete whose face is hidden by hair.
- **Direction comes out as "side" for S1 on both twisting clips,** because the rule reads it from the rotation made before 45 degrees of twist, which is only the first few frames here.
- **It costs more.** The described readers took 22 and 47 minutes and about 260,000 tokens each, against 13 and 17 minutes and about 180,000 for the direct ones.

## What the direct arm shows, and does not

- On these five clips two independent readers agree on everything except the twist count of the double full, 1 against 2.
- Their notes list the frames where the chest and the back face the camera in turn, so the count rests on something visible and checkable.
- **This is not comparable with the November numbers.** There, on Parkour Theory clips, the best model read 4 of 13 twisting clips and Claude through the API abstained on half the clips. Here the clips are the owner's, clean, of well-known tricks, and there are five. Three things also changed at once: the reader picks the trick window and gets 24 crops of it, the model is newer, and it is told to always answer.
- A reader can recognise a well-known trick and recite its counts. Nothing here separates reading from recognising.

## Limits

- Five clips, two with a twist, one owner, one gym. This ranks nothing.
- The clips are in the public repository and were used in earlier smoke tests.
- The counting code met real readings for the first time and failed on flips. A corrected rule would be a new test, not a rescue of this one.
- One protocol deviation: S1 re-opened four crops of the double cork a second time before closing its correction pass.

## Reproducing

- Code: `scripts/probe_orientation_reader.py` at commit `63f681a`, commands `overview`, `crops`, `check`, `count`. Python 3.14, numpy 2.3.4, OpenCV 4.13.0.
- Clips: `data/final_clips/`. Windows, boxes, per-frame readings and direct answers are in the JSON under `raw`; `count` on a stored reading gives the stored counts.
- Readers: Claude Fable 5.2 agents, one per run, working from neutral file names (mapping in the JSON).

## What follows

The described arm stops here. The direct arm with reader-chosen crops is worth a real test, on clips with the owner's labels and with a control for recognition. Two sets could carry it: the 36 blind clips, where it would be an added exploratory arm and needs the owner's yes because that protocol is frozen, or more of the owner's own clips.
