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
