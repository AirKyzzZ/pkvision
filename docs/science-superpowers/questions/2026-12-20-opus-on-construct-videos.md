# How well does Opus 5.5 read ten full-size Construct videos? (2026-12-20)

**Status: exploratory, first reading of clips no reader has seen.** Committed before any clip is read.

**Question:** on 10 source videos from Construct (credit: Parkour Theory), read by Claude Opus 5.5 with `.claude/skills/read-trick/SKILL.md`, on how many are the name, the flips, the twists, the rotation and what the trick starts from right?

**Why:** every reading so far used 256 pixel crops, and the last check showed the reading, not the naming step, is what limits the name. These videos are 480 to 1080 pixels wide, each is one named move, and the owner asked on 2026-12-20 to fetch them and test Opus 5.5 on them.

**Clips:** the 49 videos were fetched on 2026-12-20 with the owner's permission. Eligible: an original scene with a video, a name that is in the catalogue and that I had already turned into counts on 2026-12-16 or 2026-12-18 (Back Double Full-In Full-Out left out, since my count for it was wrong). Ten are drawn in turn from each category (Bar, Beam, Flip, Vault, Wall) in a seeded order (20261220), then shuffled and copied as c01 to c10. The table is in `2026-12-20-opus-on-construct-videos-truth.json`; the readers do not see it.

**Truth:** the site's name; flips, twists and rotation as I read them from the name before any count; what the trick starts from only where the catalogue tags the move Vault, Wall or Bar (6 of the 10). It is my reading, not the owner's.

**Scores:** exact name, truth among the three names, one step away, and each field, with the functions of `scripts/probe_trick_namer.py`.

**Predictions:** exact name on 5 of 10, among the three names on 7; flips 9, twists 7, rotation 8; start right on 5 of 6. The misses I expect: the two 360 wall runs (names), the twist of Gaet Pimp Full-In Back-Out, and one of the two triples counted as a double.

**What it changes:** these ten are the first numbers of a benchmark on which other models and other ways of reading (a skeleton first, more frames, several views) can be compared at equal clips. At 5 exact names or more, the remaining 39 videos are worth reading the same way.

**Limits:** ten clips, one reader. The clips are short and hold one move each, cut as the site cut them, which is easier than a run. I know the names and the skeleton counts of these scenes; the reader does not.

**Cost:** two Opus 5.5 agents, five clips each, expected 0.5 to 0.8 million tokens as the tool reports them.

## Added on 2026-12-20, before any Gemini reading: a second way of seeing

The owner asked for Gemini through the Antigravity command-line tool (`agy` 1.5.25, signed in on his machine; which Google account it uses could not be checked from the files). A trial on c08 showed it takes a video file as it is and describes it, in 18 seconds. That trial is the only output seen at this commit.

- **Arms:** `gemini-helium-high` and `gemini-4-hydrogen-high`, the same ten clips, one call per clip, the whole video as input, no tool, no catalogue. The prompt gives the field definitions of `read-trick` and asks for the fields and the name in the model's own words.
- **Scores:** flips, twists and rotation against the same truth. The name counts as exact when it equals the site's name once case and punctuation are dropped; with no catalogue to search, this is a harder task than the one Opus had, and it is reported as such.
- **Predictions, both arms alike:** flips 8 of 10, twists 5, rotation 8, exact name 2.
- **What it is for:** a second way of seeing on the same clips (every frame of the video, not 24 crops), at no cost in Claude tokens.

## Added on 2026-12-20, after the Gemini fields were scored and before any name was looked up

`gemini-helium-high` answered 9 clips (one call failed with an invalid argument error). `gemini-4-hydrogen-high` answered 2, then the account's quota was reached; it is not scored. Gemini had no catalogue, so its names are in its own words and none equals a site name.

- **One more step, committed here first:** Gemini's nine readings (its fields and its own words for the move, no video) go to Claude Opus 5.5 with `.claude/skills/name-from-fields/SKILL.md`, which searches the catalogue. This is the chain the owner described: one model sees, another names.
- **Prediction:** exact name on 4 of the 9, truth among the three names on 6. Opus alone from frames had 3 and 4 on these nine.
