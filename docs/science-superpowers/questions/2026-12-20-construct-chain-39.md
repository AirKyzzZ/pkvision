# Does the two-model chain hold on the other 39 Construct videos? (2026-12-20)

**Status: exploratory.** Committed before any of these 39 clips is read. The first ten are in `2026-12-20-opus-on-construct-videos.md`.

**Question:** on the 39 Construct videos not yet read (credit: Parkour Theory), how many get the site's exact name from the chain that gave 5 of 9 on the first clips: `gemini-helium-high` watches the whole video and writes the fields in its own words, then Claude Opus 5.5 names from the catalogue with `name-from-fields`?

**Why:** the owner asked on 2026-12-20 to run it on the rest, to see whether more complex tricks are recognised and whether the rotation is read properly. Two clips of difference on nine was a lead; 39 clips say whether it holds.

**Clips:** every remaining original scene with a video, shuffled by seed and copied as c11 to c49. Table: `2026-12-20-construct-chain-39-truth.json`. c02, which failed with an invalid argument error on the first run, is tried once more and reported apart.

**Truth:** the site's name for all 39. Flips and twists only for the names I had turned into counts on 2026-12-16 or 2026-12-18, before any skeleton was counted, and rotation where I had written it then. Names that are not in the catalogue cannot be found by the namer; they are counted as misses and listed.

**Scores:** exact name, truth among the three names, flips, twists, rotation, as before. Reported in whole and by kind of move: no flip, one flip, two flips or more.

**Predictions:** exact name on 16 of 39, among three names on 20. By kind: 9 of the moves with no flip that I can count, 4 of the single flips, 3 of the doubles and more. Flips right on 80 % of the clips that have a count, twists on 70 %, rotation on 85 %.

**What it changes:** at 16 or more, the chain is the method to build on and to describe in the paper, with the frames-only reading as its baseline. Well under, the first nine were luck and seeing whole videos is not enough.

**Limits:** one reading per clip. Short clips cut by the site, one move each. My count readings come from names. Gemini runs through the Antigravity tool on the owner's account, whose quota may stop the run; what is read by then is reported.

**Cost:** Gemini calls on the owner's account; three Opus 5.5 naming agents, text only, expected 0.45 million tokens as the tool reports them.

## Added on 2026-12-20, before any of the 39 clips was read

The Antigravity tool refused the first call: the account's quota was reached for both Gemini models, so none of the 39 was read. The owner then asked to reach Gemini through his OpenRouter key, with a budget of 7 dollars.

- **Reader:** `google/gemini-helium` on OpenRouter, reasoning effort high, the whole video in one request, the same prompt. As in the earlier OpenRouter probes, the video is slowed ten times because the model samples about one frame per second, and the prompt says so.
- **Clips:** all 49, the first ten included, so that one reader covers the whole set. The nine readings made through the Antigravity tool stay as they are, and the two readings of those nine clips are compared: it is the first measure of how much one model differs from itself.
- **The hypothesis and the predictions for the 39 are unchanged.**
- **Stop:** the run stops by itself when the spend reported by the gateway reaches 6 dollars.

## Added on 2026-12-21, before any of these calls: the 25 unread clips, and two Qwen readers

The owner approved more spending on Gemini and asked whether the latest Qwen video model does better, with a view to fine-tuning an open model on rented hardware later.

- **Gemini, the 25 clips left:** same model and prompt, with the thinking capped at 12,000 tokens and the reply at 16,000, and no retry on an empty reply. The first 24 were read with reasoning effort high and a reply limit of 8,192. Cap: 3 dollars.
- **Qwen, all 49 clips:** `qwen/qwen4-35b-a3b`, the open-weight model one could fine-tune, and `qwen/qwen4-max`, both on OpenRouter with the same prompt and the same slowed videos. Caps: 0.25 and 1.50 dollars.
- **Scores:** flips, twists and rotation against the same truth for every reader. Names are looked up by Opus only for Gemini's 25, to complete the chain; Qwen's names are compared in its own words.
- **Predictions:** Gemini on the 25 hard clips, among those with counts: flips right on 70 %, twists on 55 %; the chain's exact name on 7 of 25. `qwen4-35b-a3b`: flips 60 %, twists 45 %. `qwen4-max`: flips 75 %, twists 55 %. Neither Qwen beats Gemini on twists.
- Each reader is tried once on c07 before its batch, to check the settings on a twisting flip.
