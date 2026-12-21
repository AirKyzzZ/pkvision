# Does a second pass that only counts twists fix Gemini's twist count on the FIG tricks? (2026-12-21)

**Status: exploratory.** Committed before any cropped clip is sent to a model.

**Question:** on the 20 tricks of `benchmarks/fig_tricks_v1`, how many twist counts are right when `google/gemini-helium` (reasoning effort medium) is asked a second time for the twist alone, on a clip cropped on the athlete and replayed one source frame per second with the frame number burned in?

**Why:** the first reading of the whole clip, slowed ten times, got flips on 20 of 20 and twists on 14, wrong on 6 of the 7 tricks with a full twist or more. The gateway samples about one frame a second, so the first reading saw one source frame in 2.5 (25 fps clips) or one in 5 (50 fps clips), with the athlete small in a 1280-pixel frame. This pass removes both limits and asks one thing.

**Method:** `scripts/probe_twist_pass.py`, at this commit.
- `crop`: frames from 0.2 second before the owner's marked start to 0.2 second after his marked end. The athlete is found with a person detector and a path through its boxes (near the centre, larger than the others, moving against the background), cut out with room around, resized to 768 pixels, numbered, and written one source frame per second. Crops were checked by eye on contact sheets before this commit, with no model reading: 18 are automatic, on `f01` and `f06` the picker followed someone else and the athlete was marked by hand at a few frames.
- `ask`: the prompt is the constant `PROMPT` of the script. It gives the source frame rate and the flip count and direction of the first reading, not its twist. It asks for the take-off and landing frames, one line per frame of the flight saying which side of the torso faces the camera, then the count.
- `merge`: the strategy `gemini-helium_video+twist-pass` is the first reading with its twist replaced by the second pass. It is scored by `scripts/benchmark.py` on the same 20 clips.

**One hard clip first:** `f09` (triple cork, read as 0 the first time) is sent alone to check that the reply is not empty, parses, and what it costs. Its answer is kept as the answer for that clip. After it only the reply limit or the parsing may change, and any change is written in the results page.

**Predictions:** the pass does not fix it. Of the 6 twist counts the first reading got wrong (`f03`, `f09`, `f10`, `f12`, `f16`, `f19`) it gets 2 right; of the 14 it had right, 12 stay right. Total 14 of 20, no net gain. The two triples and the two doubles are still counted short, 1 right of the 4.

**What the result decides:** 18 of 20 or more: the combined strategy is the reader to build on, and naming is next. Fewer: the twist count goes to a skeleton, and the body-model step starts.

**Limits:** 20 tricks, one reading each. I wrote the prompt knowing the truth of the 20 clips and the first answers; it holds nothing about any one clip. The athlete was marked by hand on 2 clips. The pass is told the flip count, which was right on all 20 here and would not always be.

**Cost:** OpenRouter, cap 2.50 dollars.

Footage: FIG and FISE broadcasts, not in the repository.
