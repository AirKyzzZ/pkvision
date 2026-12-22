# Research log

One entry per experiment, newest last, for the paper. Each line says what was asked, what came out, and where the page is. Numbers are from the pages cited; nothing here is new. Experiments before December 2026 are not yet entered: they are in `docs/research/`, `docs/science-superpowers/`, `paper/` and the git history, and need one pass to bring in.

## December 2026: from a trained recogniser to a judge built on frontier models

| Date | Question | Result | Page |
|---|---|---|---|
| 12-14 | Can Claude name a trick by reading frames, with two readers and a referee? | Exact site name on 3 of 12 clips. Two readers agreeing did not mean a right name. | `probes/2026-12-14-claude-names-the-trick-results.md` |
| 12-15 to 12-17 | Do denser frames or a catalogue glossary name more tricks than the control? | No: 3, 3 and 2 exact of 12. Against the owner's own counts, flips right on 9 of 10, twists on 6 or 7. The old training labels differ from the owner on 3 twist counts of 6. | `probes/2026-12-15-trick-namer-round-two-results.md` |
| 12-16 | Can flips and twists be counted by geometry from Parkour Theory's Construct skeletons? | Yes on 9 of 10 scored agent-built scenes, after one fix to the counter. | `probes/2026-12-16-construct-skeleton-counts-results.md` |
| 12-18 | Does that hold on 28 new Construct scenes? | 14 of 18. The counter fails on tucked side flips, on clips that include a roll and on bar swings. | `probes/2026-12-18-construct-new-scenes-results.md` |
| 12-19 | Given the same written reading, does a better naming step find more names? | No: 2 of 12 against 3. The reading is the limit, not the naming. | `probes/2026-12-19-name-from-fields-results.md` |
| 12-20 | How does Opus 5.5 read ten full-size videos? | Exact name 3 of 10, flips 8, twists 6. Full size alone does not help. | `probes/2026-12-20-opus-on-construct-videos-results.md` |
| 12-20 | Does a model that takes the whole video see more? | Gemini Helium on nine clips: flips 8, twists 7 (Opus from frames: 7 and 5). Gemini sees, Opus names: 5 exact of 9 against 3. | same page |
| 12-20 | Does the two-model chain hold on more clips? | 12 exact of 24 read; the 25 unread clips were the hard ones, so the question stays open. | `probes/2026-12-20-construct-chain-39-results.md` |
| 12-21 | Does the chain hold on all 49 Construct clips? | Exact name 15 of 49, 3 of the 25 hard ones; flips 31 of 35, twists 28 of 35. It does not name complex tricks yet. | `benchmarks/construct_v1/LEADERBOARD.md` |
| 12-21 | First truth from a judge: 20 tricks the owner labelled in four FIG runs | Gemini on whole clips: flips 20 of 20, start 19, twists 14, wrong on every multiple twist. Qwen4-35B far behind. | `probes/2026-12-21-fig-tricks-v1-results.md` |
| 12-21 | Is our copy of the catalogue complete? | No: 1,837 of the site's 2,088 moves. Brought up to date, with the full graph of links between moves. | `data/parkourtheory_graph.json` |
| 12-21 | One scorer for every strategy | `benchmarks/construct_v1`: 49 clips, a leaderboard rebuilt by `scripts/benchmark.py`. `benchmarks/runs_v1`: a page to label whole runs. | `benchmarks/` |
| 12-21 | Does a second Gemini pass that only counts twists, on every frame and cropped on the athlete, fix the twist count on the FIG tricks? | No: 12 of 20 against 14. It fixes the triple cork and one double cork, breaks four counts that were right, and its errors go both ways. The twist count goes to a skeleton. | `probes/2026-12-21-fig-twist-pass-results.md` |
| 12-21 | Does a body model run on video give a skeleton good enough to count twists? | On the FIG tricks 15 of 20 against 14 for Gemini, 8 of the 11 twisting ones against 5. Triple cork measured at 3.10 turns. Weak on side flips and bar moves. | `probes/2026-12-21-panel-of-three-results.md` |
| 12-21 | What does Opus 5.6 read from one sheet of numbered frames per trick? | FIG: flips 20 of 20, twists 17. Construct: flips 34 of 35, twists 31. The best single reader so far. | same page |
| 12-21 | Is the median of Gemini, Opus 5.6 and the skeleton better than one reader? | Rule chosen on the FIG tricks (18 of 20), then frozen and tested on Construct: 32 of 35 against 28 for Gemini and 31 for Opus alone. | same page |
| 12-22 | Can the skeleton count twists with no flight marks? | Not reliably: 27 of 43 named moves, 22 of 35 on Construct. Close when the flight is found (2.85 for a triple), so the reader keeps marking take-off and landing. | `probes/2026-12-22-name-backtest-results.md` |
| 12-22 | Can tricks be found in a whole run from the skeleton alone? | Yes for recall: 20 of 20 labelled tricks in 4 runs, among 43 windows. About half the windows on new runs are rolls, cartwheels, logos or lost tracking, so a look is still needed. 40 clips read and sealed for a blind test. | `questions/2026-12-22-blind-runs.md` |
| 12-22 | How close is the skeleton from video to Parkour Theory's 3D scenes? | 18 degrees off in trunk orientation, median of 32 clips. Weak on bar moves, where the body sometimes faces the wrong way. | `probes/2026-12-22-body-model-vs-construct-results.md` |
| 12-22 | Is Opus 5.6 better when it reads three times, or sees the flight larger? | The median of three readings gets 50 of 55 twists, the same as the panel, with no Gemini and no skeleton. Zooming does not help (49). | `questions/2026-12-22-opus-votes.md` |
| 12-22 | Does the name get better when Opus 5.6 sees the frames and the catalogue together? | Yes: 25 exact names of 49 against 15, right alone on 12 clips and wrong alone on 2. Seven of the 49 names were missing from the catalogue copy, so 42 was the most possible. | `questions/2026-12-22-name-from-sight.md` |

All pages are under `docs/science-superpowers/`. Each has its question and predictions committed before the run.

## Mistakes that cost something, and what changed

- **A flip formula that shrank under a lean** (12-16): a twisting double read 1.77 turns. Found because the hand-made scenes were set aside as a check on the counter. Now a test.
- **A search command that returned nothing as written** (12-17): one arm of the second naming run was not tested as designed. Found afterwards in the transcripts, corrected on the published page. Now every command of a skill is run exactly as written before a run.
- **A reply limit too low for a thinking model** (12-20): 25 of 49 paid calls came back empty, three times each. Now a hard clip is tried first and an empty reply is not retried.
- **My own reading of a name** (12-16): Back Double Full-In Full-Out has three twists, not two. Truth read from names needs the owner's check.
- **Work kept in a temporary folder** (12-19): the system cleared it after three days. Nothing published was lost. Work now lives in a durable folder.
- **A crop that followed the wrong person** (12-21): the first athlete picker locked on the crowd or a cameraman on 2 clips of 20. Found on contact sheets before any paid call; the athlete was marked by hand on those two. Crops are looked at before a run.
- **An old catalogue in the reader's folder** (12-22): the naming readers searched a copy without 266 newer moves, so 7 of the 49 Construct names could not be found. Found before the next run, when its answers were checked against the catalogue. Now that check runs first.

## What is not known yet

- Whether any strategy names complex tricks: the hardest Construct clips are the least read.
- Whether another twist prompt, or several readings voted, does better than the one tried on 12-21.
- Whether the panel of three beats Opus 5.6 alone: one clip of difference on each set.
- Anything about whole runs, high frame rates or several cameras: no such data is labelled yet.
- How faithful Parkour Theory's reconstructions are to their videos.

## Credit

Parkour Theory, for the catalogue, the clips, the Construct scenes and their source videos.
