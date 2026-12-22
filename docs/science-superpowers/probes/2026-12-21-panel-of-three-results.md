# Results: a skeleton from video, Opus 5.6 on frame sheets, and the panel of three (2026-12-21)

**Status: exploratory, with one rule frozen before its test.** Questions, methods and predictions, each committed before its run: `../questions/2026-12-21-body-model-twist.md`, `../questions/2026-12-21-opus56-frame-sheets.md`, `../questions/2026-12-21-panel-of-three.md`. Credit: Parkour Theory (Construct clips and names), FIG and FISE (competition footage).

## Answer

The median of three different readers gets more twists right than Gemini alone on clips where the rule was not chosen: 32 of 35 on Construct against 28, and 8 of the 9 twisting moves against 5. The difference is 4 clips to 0 (p = 0.125), so it is not proven.

| Twists right | FIG tricks (20) | With a twist (11) | Construct (35) | With a twist (9) |
|---|---|---|---|---|
| Gemini Helium, whole video | 14 | 5 | 28 | 5 |
| NLF skeleton, counted by geometry | 15 | 8 | 23 | 4 |
| Opus 5.6, one frame sheet per trick | 17 | 9 | 31 | 7 |
| Median of the three | 18 (rule chosen here, not a test) | 10 | **32** (the test) | **8** |

Flips: Opus 5.6 is right on 20 of 20 and 34 of 35, Gemini on 20 and 31.

Predicted on Construct: Opus 27, skeleton 25, median 30; on the twisting moves 5, 6 and 7. Predicted on FIG: skeleton 13, Opus 14.

## What each reader is good at

- **Skeleton.** NLF run on four rotations of each crop, with the smoothest path kept, follows the body through the inverted phase. On clear flights the raw turns are close to the label: triple cork 3.10, double corks 2.04 and 2.14, raiz full 1.05. It fails on tucked side flips (Triple Side Flip reads 2.5 twists), on bar moves, and on turns without a flip. The first is the counter's known fault of 12-18, not the pose.
- **Opus 5.6.** One image of up to 48 numbered crops is enough for most counts. It missed the triple full (2), the sideflip (1), the raiz full (2) and, on Construct, four clips.
- **Gemini.** Undercounts multiple twists. When it invents a twist on a plain move it is a half (3 clips of Construct), where the skeleton can be off by two.

## What this does not show

- Against Gemini the panel fixes 4 Construct clips and breaks none. That is 4 clips, not a settled margin.
- **The panel beats Opus 5.6 alone by one clip on each set.** That is within luck. Whether the two extra readers are worth their cost is open.
- The Construct truth is Claude's reading of the names, not the owner's.
- The prompt for Opus warns that multiple twists are easy to undercount. It was written knowing that Gemini had undercounted on the FIG tricks.
- The skeleton uses flight marks from a model, so the readers are not fully independent. For Construct the prompt also added definitions for moves without a flip. **This departs from the frozen page, which said "same prompt",** and only Opus got them. Without the four no-flip 360 moves the result is 28 against 25.
- Always answering "no twist" gets 26 of 35 on Construct and 9 of 20 on the FIG tricks. Construct barely tests twist counting. (Added 2026-12-22 after an audit.)
- On c21 the crop follows a bystander during the flight, for Opus and for the skeleton. Gemini saw the full picture. (Added 2026-12-22.)

## Next

A blind test on competition runs nobody has labelled: predictions committed first, then the owner's labels.

## Cost

No paid call. About 370,000 tool-reported Claude tokens for 55 sheets. NLF: about 9 frames a second on the owner's RTX 2060.
