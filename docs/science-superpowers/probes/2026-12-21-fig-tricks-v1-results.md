# Results: two video readers on 20 competition tricks, against a judge's labels (2026-12-21)

**Status: exploratory.** Question and predictions: `../questions/2026-12-21-fig-tricks-v1.md`, committed before any clip was read. Truth: the owner's labels of 20 tricks in four FIG freestyle runs. Benchmark: `benchmarks/fig_tricks_v1`. The footage belongs to the FIG and FISE and is not in the repository.

## Answer

| | Clips read | Flips | Twists | Rotation | Travel | Start |
|---|---|---|---|---|---|---|
| `gemini-helium`, whole clip | 20 | 20 of 20 | 14 of 20 | 18 of 20 | 13 of 20 | 19 of 20 |
| `qwen4-35b-a3b`, whole clip | 12 | 9 of 12 | 5 of 12 | 6 of 12 | 4 of 12 | 8 of 12 |

Predicted for Gemini: flips 15, twists 9, rotation 16, travel 12, start 11. It did better than predicted on every field. Predicted for Qwen: flips 12 of 20, twists 5, rotation 13; it answered only 12 clips (the other calls failed at the provider) and is behind Gemini on every field.

## What Gemini gets and what it misses

- **Flips: all 20**, on real broadcast footage with a moving camera, doubles included.
- **What the trick starts from: 19 of 20.** On the Construct clips this was the weak point; here the wall, the bars and the ledges are read right.
- **Twists: right whenever there is none or a half, wrong on every trick with a full twist or more except one.** Triple cork read as 0, round-off triple full as 1, the two double corks as 0.5 and 1, the wall cork as 0, the raiz full as 0.5. The one it got is the full in the first flip of the double. This is the miss predicted, and it is the whole gap: 6 of the 6 twist errors.
- **Travel: 13 of 20.** The weakest field after twists.
- **Names:** Gemini has no catalogue and the owner used his own words, so only two match word for word (double webster, sideflip). Several others say the same thing differently (castaway for swing cast, standing back tuck for backflip, Webster half for what the owner calls an A twist). Whether those count is the owner's call.

## What it changes

- For a judge the count comes first, and on real footage the flip count and the starting point are already usable. The twist count on corks and multiple fulls is not: it is the one thing to fix, and it is where a skeleton did best on the Construct scenes.
- The open model that could be fine-tuned starts far behind, which is the room a fine-tune has.

## Limits

20 tricks from four runs, one reading each, 25 frames a second. The owner's convention counts a cork as one flip. Clips start 1.5 seconds before the marked start.

## Cost

Gemini 0.70 dollar for 20 clips, Qwen under one cent, through OpenRouter.

Per clip: `benchmarks/fig_tricks_v1/results/` and `LEADERBOARD.md`.
