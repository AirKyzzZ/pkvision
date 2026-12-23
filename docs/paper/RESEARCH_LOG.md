# Research log

One entry per experiment, newest last, for the paper. Each line says what was asked, what came out, and where the page is. Numbers are from the pages cited; nothing here is new. Rows from March to early December 2026 were added on 2026-12-22 from the old pages and checked by a second reader; the full notes on where two pages disagree are kept with the author.

## March and April 2026: trained models, 3D bodies, then naming by vision models

| Date | Question | Result | Page |
|---|---|---|---|
| 03-23 | Can a skeleton network (ST-GCN) trained on synthetic variations name tricks? | 89 of 89 on real clips, but not a test: the training notebook adds the same 89 clips to its training data (counted from the raw files). No held-out score found. | `data/models/stgcn_eval_results.json` |
| March, no exact date | Do 2D pose and hand-written physics name tricks? | Works on clean side-on clips, breaks when the camera moves or films from behind. No number given. | `paper/sections/04_journey.tex` |
| 03-25 to 03-29 | Does a 3D body model (GVHMR) count flips and twists? | Within 10% on close-up backflip, frontflip and gainer. On competition footage it fails: total rotation up to 76% too high on off-axis tricks, a double cork read at 3.97 turns for 2.5. | `paper/sections/04_journey.tex` |
| 03-29 | Does matching motion against 80 reference clips help the 3D reading? | Double Cork ranked second and B-Twist found. No scored test, only the commit message. | commit `8559937`, not pushed |
| before 04-12, no exact date | Does metric learning on 1,618 clips in 43 families separate tricks? | No: Recall@1 of 9% after 50 epochs, every query fell on the same family. | `paper/sections/04_journey.tex` |
| before 04-12, no exact date | Can four VideoMAE heads read context, direction, flip and twist? | 55% mean accuracy after six epochs, then the run was cut by a time-out. | `paper/sections/04_journey.tex` |
| before 05-15, no exact date | Does CLIP name tricks with no training? | 37 to 48% on four-way attributes, 0% exact names on 10 clips. | `paper/sections/04_journey.tex` |
| 04-09 | Can vision models name 13 single tricks from a script? | Claude Sonnet 4.5: 0 of 13. Gemini 2.5 Flash: 1 of 5. Qwen2.5-VL 72B: 0 of 7, of which 3 were rate-limit errors. | `paper/sections/05_experiments.tex`, `paper/experiments/results.jsonl` |
| 04-09 | Is one strip of 8 frames better for Claude than 8 separate files? | It removed the invented stories, not the errors. Separate files 1 exact of 5, strip 0 of 13 (counted from the raw files). | `paper/sections/05_experiments.tex` |
| 04-09 | Does cutting a run where the body is upside down find the tricks? | Three segments on one run, overlapping its three tricks. No recall measured on other runs. | `paper/sections/05_experiments.tex` |
| 04-12 | Do pose rules plus a decoder over the 149 FIG tricks beat the vision models? | 2 of 13 exact, and 2 against 1 for Gemini on the five shared clips. With perfect hand-written cues the decoder gets 8 of 9: the reading is the limit. | `paper/experiments/NOTES_2026-04-12.md` |
| 04-14 | Do the learned attribute heads help those rules? | No: 1 of 13 exact against 2, right name in the top five on 3 against 2 (counted from the raw file, no page). | `paper/experiments/results_v4.jsonl` |

## May to July 2026: the decoder holds, the labels do not

| Date | Question | Result | Page |
|---|---|---|---|
| 05-15 | Given perfect cues, does the FIG decoder find the name on 67 tricks it was not tuned on? | 73.1% first, 85.1% in the top three. Under the 80% gate. Not circular: 71.6% without the hand-tuned bonuses. | `docs/superpowers/specs/2026-05-16-cue-contract.md` |
| 05-16 | Are the decoder's confusions harmless for the score? | No: the difficulty score is right on 74.6%, only 1.5 points above the name. The FIG table copy has 15 duplicate aliases, several wrong. | `docs/superpowers/specs/2026-05-16-cue-contract.md` |
| between 05-15 and 09-28, no exact date | Which pose model holds best at the top of the flip, on 25 hard clips? | Close: mean confidence 0.575 for YOLO11x and 0.551 for RTMPose, usable frames 80% and 88%. RTMPose was kept. | `data/keypoints/pose_audit_report.json` |
| 05-31 | Can a small network read the cues from skeletons? | Weakly: macro-F1 about 0.4 per cue, about 13% once combined. Predicting the score directly barely beats the mean (error 0.937 against 1.032). | `docs/superpowers/specs/2026-06-01-data-flywheel-clean-existing-design.md` |
| 05-31 | Does pretraining on unlabelled skeletons help? | A little: macro-F1 0.385 against 0.362. | unpushed branch `phase2/research`: `docs/science-superpowers/survey/2026-10-25/21-learned-skeleton-path.md` |
| 06-07 | Can the trick's name correct its labels? | The parser is right on 98% of the flips and directions it gives, not trusted on twist. Its 51 corrections changed nothing: macro-F1 0.390 to 0.387. | same page; `questions/2026-09-28-pkvision-feasibility.md` |
| 07-12 | Do two Claude readers agree on the 99 gold clips, and with our labels? | With each other: flip 96%, twist 93%, direction 93%, context 94%. Our gold labels differ from them on about 17% of flips and 35% of twists. | `docs/MORNING_REPORT_2026-07-12.md` |
| 07-12 | Can Claude read flips and twists from 24-frame grids of 12 chosen gold clips? (not blind, no human truth) | Flips 11 of 11 and twists 10 of 11, then 9 and 8 of 10 on a second run. Never confirmed blind. | `survey/2026-09-28/02-video-vlms.md` |
| 07-12 | Does relabelling 65 training clips with Claude help the CueModel? | Flip yes: 40.7% to 49.2%, positive on 3 seeds of 3. Twist, direction and context stay within noise. | `docs/MORNING_REPORT_2026-07-12.md` |

## September and October 2026: count, don't learn

The October pages are on branches that were never pushed, named in the last column.

| Date | Question | Result | Page |
|---|---|---|---|
| 09-28 | Is iPhone-only trick reading feasible? (seven literature tracks, no data) | Conditional go. In diving, rules on a 2D skeleton count twists at 93.3% and somersaults at 97.3%. Nothing measured on parkour. | `survey/2026-09-28/00-synthesis.md` |
| 10-25 | Can Claude read flips, direction and twists from one grid of 24 frames? | Not enough: both models say one flip on nearly every clip and miss all three doubles. Direction agrees with the name on 12 of 19 for Opus, twist on 1 of 6. Played backwards, Opus reverses its direction on 13 of 17: it does see motion. | unpushed branch `phase2/research`: `docs/science-superpowers/results/2026-10-vlm-blind-probe.md` |
| 10-25 | Which pose model gives the counter the cleanest signal, on 12 clips? | None: twist read on 0 of 12, flips right on 1 at best. The failures come earlier: wrong person, cuts, moving camera. | unpushed branch `phase2/pose-probe`: `docs/science-superpowers/results/2026-10-pose-arm-probe.md` |
| 10-25 | Where does the counter break on a cork, on synthetic skeletons? | 46 confident errors in 360 runs, 36 of them "no flip" on a cork seen from the front. Two guards bring it to 0, by refusing to answer. | unpushed branch `integration/phase2`: `docs/science-superpowers/results/2026-10-cork-synthetic.md` |
| 10-27 | Are full frames better than crops for the counter? | Yes: flight found on 43.9% of clips against 19.0%. Still weak: it answers 24 of 143 flip clips and agrees with the name on 9. | unpushed branch `integration/phase2`: `docs/science-superpowers/results/2026-10-27-design-probe-fullframe.md` |
| 10-28 | Do a steady camera, better flight detection and repaired poses help? | Agreement goes from 9 of 24 answered to 25 of 28. But 115 of the 143 flip clips get no answer, and it was tuned on these clips. | same page |
| 10-28 | Does the counter invent flips on 59 vaults and precisions? | Eight, brought back to four by refusing to count around a planted hand. | same page |
| 10-31 | Does picking the performer among everyone in frame help? | No: agreement falls from 25 to 17 on 155 clips. The flipping athlete drops out of the detections. Not adopted. | same page |
| 10-31 | Does also reading each frame upside down help? | Frame by frame, no gain: 6 reads won, 6 lost. Choosing by runs of frames gives 28 against 25, the size of the noise between two extractions. Kept as an option only. | same page |
| 10-28 | Does a small learned model beat the counting rules? | On direction: macro-F1 0.59 to 0.61, 61% of clips answered at 79% agreement, against 5% for the rules. Not on one flip against two or more. | unpushed branch `integration/phase2`: `docs/science-superpowers/results/2026-10-28-learned-baseline-design.md` |
| 11-01 | Can its confidence be trusted once calibrated? | Better: at a 90% target it answers 23% of direction clips at 90%, where the rules answer 6% at 75%. Of its 9 "two flips or more" readings, 4 were right. | same page |

## November 2026: pre-registered probes

| Date | Question | Result | Page |
|---|---|---|---|
| 11-04 | Does a training-free counter read twists on parkour? (pre-registered) | No, killed: 3 of 12 with all three pose variants, the same as always answering zero. None of the 4 clips with two twists or more. | `probes/2026-11-04-rule-counter-results.md` |
| 11-04 | How often is the skeleton on the wrong person, and does choosing the athlete save the counter? | Roughly 12 to 37% of clips have a wrong frame. The selector leaves the counter at 3 of 12. | `probes/2026-11-04-person-selection-audit.md` |
| 11-08 | Do skeletons invented on empty frames explain the CueModel's plateau? (pre-registered) | No detectable effect: macro-F1 0.373 to 0.370. 9.9% of frames held an invented skeleton. | `probes/2026-11-08-clean-pose-cue-results.md` |
| 11-25 | Does that result hold after rebuilding the machine? | Yes: 0.374 against 0.370. | `probes/2026-11-25-windows-rebuild-repro.md` |
| 11-26 | Why is the CueModel stuck near 0.37? (exploratory) | The training labels have no "not a flip" class: 1,519 of 1,523 clips are marked as flips, and Parkour Theory says 295 of 1,503 are not. The flip counter is right on 30%, against 73% for a constant. | `docs/research/2026-11-26-direction-review.md` |
| 11-26 | Does adding that class help? (pre-registered) | Yes: macro-F1 0.374 to 0.456, five seeds of five. Flip and direction gain, twist falls from 0.366 to 0.279 on 13 clips. Accuracy is still under a constant answer. | `probes/2026-11-26-pt-label-fix-results.md` |
| 11-26 | Would more clips of the same kind help? (exploratory) | Little: 0.359 with 368 clips, 0.442 with 737, 0.456 with 1,474. | same page |
| 11-26 | How do four vision-model set-ups do on the gold clips? (exploratory) | Gemini 3.8 Flash on video is the first above a constant: flip 0.805 against 0.683, direction 0.776 against 0.659. None beats "always zero" on twist. Opus 5.5 said "unsure" on 47 of 99. | `probes/2026-11-26-vlm-gold-exploratory.md` |
| 11-26 | Who reads three of the owner's clips best, Opus 5.5 or the counter? (exploratory) | Opus: flips 3 of 3, twists 1 of 3. The counter is right on the two sharp clips and wrong on the blurred 27 fps one. | `probes/2026-11-26-own-clips-exploratory.md` |
| 11-26 | Does dropping the labels Gemini contradicts help the CueModel? (pre-registered) | Not run to the end: 549 of 1,474 clips answered when the spending cap was reached. No result page found. | branch `probe/vlm-second-opinion-2026-11`: `docs/science-superpowers/probes/2026-11-26-vlm-second-opinion-prereg.md` |
| 11-28 | Does the counter work on 200 dives with official counts? (pre-registered) | No: somersaults 24%, twists 35.5%, both under a constant (51% and 39.5%). The skeleton drops out in the fast tucked rotation. | `probes/2026-11-26-diving-counter-results.md` |
| 11-30 | Can the counter bridge the missing frames, and does a diver-trained skeleton help? (tuned on the same 200 dives) | Somersaults 0.240 to 0.665 with the new counter, 0.880 with the diver-trained skeleton as well. | `probes/2026-12-03-diving-confirm-prereg.md` |

## Early December 2026: diving

| Date | Question | Result | Page |
|---|---|---|---|
| 12-06 | Does that chain hold on 200 fresh dives? (pre-registered) | Yes: somersaults 0.875 with the diver-trained skeleton, 0.655 with ours, 0.225 for a constant. Twists are still not counted. | `probes/2026-12-03-diving-confirm-results.md` |
| 12-07 | Does a general skeleton reach the diver-trained one? (exploratory) | No: the best, ViTPose++ huge, gets 0.725 against 0.880 on dives. On 47 parkour clips the diver-trained one is the worst: 20 flips right, against 28 for a constant. | `probes/2026-12-07-skeleton-bakeoff-results.md` |
| 12-08 and 12-09 | How many annotated images does a diver-level skeleton need? (exploratory) | About a hundred: 0.490 with none, 0.710 with 30, 0.860 with 100, 0.870 with 3,000. | `probes/2026-12-07-pose-learning-curve-results.md` |
| 12-14 | Is describing the torso frame by frame better than asking for the count? (five clips) | No. Asked directly, two readers get flips 4 of 4 and twists 4 and 5 of 5. Describing gives flips 3 of 4, twists 4 and 3 of 5. | `probes/2026-12-14-orientation-reader-results.md` |

## December 2026: from a trained recogniser to a judge built on frontier models

| Date | Question | Result | Page |
|---|---|---|---|
| 12-14 | Can Claude name a trick by reading frames, with two readers and a referee? | Exact site name on 3 of 12 clips. Two readers agreeing did not mean a right name. | `probes/2026-12-14-claude-names-the-trick-results.md` |
| 12-15 to 12-17 | Do denser frames or a catalogue glossary name more tricks than the control? | No: 3, 3 and 2 exact of 12. Against the owner's own counts, flips right on 9 of 10, twists on 6 or 7. The old training labels differ from the owner on 3 twist counts of 6. | `probes/2026-12-15-trick-namer-round-two-results.md` |
| 12-16 | Can flips and twists be counted by geometry from Parkour Theory's Construct skeletons? | Yes on 9 of 10 scored agent-built scenes, after one fix to the counter. | `probes/2026-12-16-construct-skeleton-counts-results.md` |
| 12-18 | Does that hold on 28 new Construct scenes? | 14 of 18. The counter fails on tucked side flips, on clips that include a roll and on bar swings. | `probes/2026-12-18-construct-new-scenes-results.md` |
| 12-19 | Given the same written reading, does a better naming step find more names? | No: 2 of 12 against 3. The reading is the limit, not the naming. | `probes/2026-12-19-name-from-fields-results.md` |
| 12-20 | How does Opus 5.5 read ten full-size videos? | Exact name 3 of 10, flips 8, twists 6. Full size alone does not help. | `probes/2026-12-20-opus-on-construct-videos-results.md` |
| 12-20 | Does a model that takes the whole video see more? | Gemini Helium on nine clips: flips 8, twists 7 (Opus from frames: 7 and 5). Gemini sees, Opus names: 5 exact of 9 against 3. When Gemini read the same nine clips again by another route, the chain got 3, the same as Opus alone. | same page |
| 12-20 | Does the two-model chain hold on more clips? | 12 exact of 24 read; the 25 unread clips were the hard ones, so the question stays open. | `probes/2026-12-20-construct-chain-39-results.md` |
| 12-21 | Does the chain hold on all 49 Construct clips? | Exact name 15 of 49, 3 of the 25 hard ones; flips 31 of 35, twists 28 of 35. It does not name complex tricks yet. | `benchmarks/construct_v1/LEADERBOARD.md` |
| 12-21 | First truth from a judge: 20 tricks the owner labelled in four FIG runs | Gemini on whole clips: flips 20 of 20, start 19, twists 14, wrong on every multiple twist. Qwen4-35B far behind. | `probes/2026-12-21-fig-tricks-v1-results.md` |
| 12-21 | Is our copy of the catalogue complete? | No: 1,837 of the site's 2,088 moves. Brought up to date, with the full graph of links between moves. | `data/parkourtheory_graph.json` |
| 12-21 | One scorer for every strategy | `benchmarks/construct_v1`: 49 clips, a leaderboard rebuilt by `scripts/benchmark.py`. `benchmarks/runs_v1`: a page to label whole runs. | `benchmarks/` |
| 12-21 | Does a second Gemini pass that only counts twists, on every frame and cropped on the athlete, fix the twist count on the FIG tricks? | No: 12 of 20 against 14. It fixes the triple cork and one double cork, breaks four counts that were right, and its errors go both ways. The twist count goes to a skeleton. | `probes/2026-12-21-fig-twist-pass-results.md` |
| 12-21 | Does a body model run on video give a skeleton good enough to count twists? | On the FIG tricks 15 of 20 against 14 for Gemini, 8 of the 11 twisting ones against 5. On both sets together it does not beat always answering "no twist" (38 against 35 of 55). Triple cork measured at 3.10 turns. Weak on side flips and bar moves. | `probes/2026-12-21-panel-of-three-results.md` |
| 12-21 | What does Opus 5.6 read from one sheet of numbered frames per trick? | FIG: flips 20 of 20, twists 17. Construct: flips 34 of 35, twists 31. The best single reader so far. | same page |
| 12-21 | Is the median of Gemini, Opus 5.6 and the skeleton better than one reader? | Rule chosen on the FIG tricks (18 of 20), then frozen and tested on Construct: 32 of 35 against 28 for Gemini and 31 for Opus alone. Not a settled margin (4 clips to 0, p = 0.125), and always answering "no twist" gets 26. The Construct prompt had extra definitions that the frozen one did not. | same page |
| 12-22 | Can the skeleton count twists with no flight marks? | Not reliably: 27 of 43 named moves, 22 of 35 on Construct. Close when the flight is found (2.85 for a triple), so the reader keeps marking take-off and landing. | `probes/2026-12-22-name-backtest-results.md` |
| 12-22 | Can tricks be found in a whole run from the skeleton alone? | Yes for recall: 20 of 20 labelled tricks in 4 runs, among 43 windows, on the runs used to set it. About half the windows on new runs are rolls, cartwheels, logos or lost tracking, so a look is still needed. 40 clips read and sealed for a blind test. | `questions/2026-12-22-blind-runs.md` |
| 12-22 | How close is the skeleton from video to Parkour Theory's 3D scenes? | 18 degrees off in trunk orientation, median of 32 clips. Weak on bar moves, where the body sometimes faces the wrong way. | `probes/2026-12-22-body-model-vs-construct-results.md` |
| 12-22 | Is Opus 5.6 better when it reads three times, or sees the flight larger? | The median of three readings gets 50 of 55 twists, the same as the panel, with no Gemini and no skeleton. Zooming does not help (49). | `questions/2026-12-22-opus-votes.md` |
| 12-22 | Does the name get better when Opus 5.6 sees the frames and the catalogue together? | Yes: 25 exact names of 49 against 15, right alone on 12 clips and wrong alone on 2 (p = 0.013). Both the model and the input changed, so the gain cannot be split between them. Six of the 49 names were missing from the catalogue copy, so 43 was the most possible. One clip counted wrong (c11) shows the catalogue's own video for the name Opus gave. | `questions/2026-12-22-name-from-sight.md` |
| 12-22 | Can three Opus 5.6 judges give a whole run the panel's difficulty score, on 22 unseen runs of the 2022 Worlds? | It ranks them (Spearman 0.86, 0.62 to 0.95) but its raw points are 3.3 too high, no better than a constant (2.55). A straight line fixed on ten other runs brings the error to 1.37 (18 runs against 4, p = 0.004); one human judge is at 0.23. Our own stricter rule did not hold on test. The venue screen with names and other athletes' totals was left visible, and 12 of 66 judges opened another run's pictures by accident; the result stands without them. | `questions/2026-12-22-run-difficulty.md` |
| 12-22 | How often does Opus 5.6 give the exact name on 142 fresh catalogue clips, with 2,103 names to choose from? | 97 of 142 (68%, 60 to 75%) for one agent per clip that settles between the names of four earlier readings, against 79 (56%) for a single reading ten clips at a time (21 clips to 3, p < 0.001). Flips 55 of 57, twists 51 of 57, against 27 and 29 for "one flip, no twist". Weak on twisting moves (39 of 67). Better than on dev, probably by chance; the commands of all 329 agents were checked and none reached the answers. | `questions/2026-12-22-names-on-fresh-clips.md` |
| 12-22 | Can Opus 5.6 say how a trick was landed? | On the 20 labelled FIG tricks, 15 right against 12 for always "clean" (p = 0.45, too few clips to prove it). It finds 7 of the 8 faulty landings with 2 false alarms. Most errors are about intent: it cannot tell a chosen roll or hand from a save. | `questions/2026-12-22-landing-sheet.md` |
| 12-22 | Does it help to tell the readers what a judge counts as a chosen move and what as a save? | Partly. The owner looked at ten landings again: 6 of 10 match his own first word, and he takes 0 to 0.5 points where our scorer took up to 32. With his distinction the false crashes disappear (mean error 0.06 against 0.09 for always 0), but the readers now miss 3 of 4 small saves. Tuned on the same clips; a fresh test on the 40 blind clips is sealed. | `questions/2026-12-22-landing-sheet.md` |
| 12-23 | Does the AI's trick name lead to the right points in the French and FIG tables? | On the test clips whose true name has a row (91 French, 86 FIG, of 142), the AI's name gives the same starting points on 79% and 80%. But only 1 or 2 clips are exactly a row: nearly every trick needs a raise that neither code puts a number on. Links made by three agents from text, not checked by a human. | `questions/2026-12-23-name-to-points.md` |
| 12-23 | Can Opus 5.6 see from the last 15 seconds that a run was marked "did not finish"? | No: 15 of 28, then 16 of 28 after repairing a cut that was 2.5 seconds too early. The label was the wrong one: many of these athletes end the run early on purpose, with no fall, and the length of the video alone ranks them (AUC 0.86). It says nothing on falls. | `questions/2026-12-23-failed-runs.md` |
| 12-23 | Do right counts give the right points? | No. On 40 clips, the true flips and twists give the FIG starting points 3 times (error 0.90), the name read by the AI 32 times (0.28). Part of the gap is built in, since an exact name shares the truth's link. Exploratory. | `questions/2026-12-23-counts-to-points.md` |
| 12-23 | What did the paper reviewers find in our own pages? | Two faults. The promised counts on 184 clips were never reported: 84% of flips and 79% of twists, against 96 and 89% on the clear clips. And our human yardstick was half the gap between two judges by construction: the corrected AI is about three times further from the panel than a judge, not six. | `questions/2026-12-22-names-on-fresh-clips.md`, `questions/2026-12-22-run-difficulty.md` |
| 12-23 | Can Opus 5.6 list the tricks of a full competition run, with nobody cutting the clips? | Yes on the 4 runs we know: 20 of 20 labelled tricks found, 20 flips and 18 twists right when two of three readers agree. Development only: these tricks were used many times. Four fresh runs are next. | `questions/2026-12-23-full-run-tricks.md` |
| 12-23 | How good is the list on four full runs nobody had labelled? | Checked by the owner: 30 tricks listed, none invented, one missed, 30 flips and 28 twists right, 21 names accepted (70%). The owner saw the list before marking, so this is flattered. Most wrong names are vocabulary. When all readers are sure, 29 of 29 twist counts are right on the eight runs. | `questions/2026-12-23-full-run-tricks.md` |
| 12-23 | Does the second method, with the judge's words and a fourth reader, hold on four unseen full runs? | Checked by the owner: 24 tricks listed, all real, 24 flips and 23 twists right, 18 names (75%, 55 to 88%; predicted 80%). Missed tricks are not measured, since the owner opened the list before marking. The errors are entries (scoot), one combination and one twist. | `questions/2026-12-23-full-run-tricks.md` |
| 12-23 | Can a movement with no name be described? | On 24 computer-drawn flights, 12 of them pairs of flips and twists found in no table or catalogue: the counter gets 24 of 24 on the exact skeleton (close to a check of the code), and a vision-language reader without catalogue gets 24 of 24 from drawn pictures (predicted 14). Twelve of 12 still means 76 to 100%. Clean drawings, not real video. | `questions/2026-12-23-two-pillars.md` |
| 12-23 | On fresh video, does the rebuilt body read twists, and does it help the vision-language reader? | Not shown, as predicted. 57 clips, no names given: constant 29 twists, body 34 with the flight marked (12 to 7, p = 0.36), pictures 47, pictures and body 48 (2 to 1, p = 1). The body of another clip does as well: 47. Pictures alone clearly beat the constant (22 to 4, p = 0.001). | `questions/2026-12-23-two-pillars.md` |
| 12-23 | Which fault of the 3D body breaks the count? (24 synthetic flights, 18 degrees of error added; exploratory) | Facing backwards for a tenth of the flight: flips 100%, twists 35%. Flight cut by up to 8 frames a side: flips 45%, twists 97%. On video, wrong facing explains some of the 13 wrong reference clips, not most: 8 of them also fail with the reference body between the same marks. Recount of the 35 scenes: constant 12, reference body 28 on the whole scene and 25 between the marks, video body 22 | `questions/2026-12-23-two-pillars.md` |
| 12-23 | Does the truth of the 57 clips hold when a judge checks it? | 50 of 57 counts confirmed, 7 changed (predicted 5 to 12). On the judge's truth, twists right: constant 28, marked body 37 (14 to 5, p = 0.06), pictures 50, pictures and body 52 (3 to 1, p = 0.63). The conclusions do not change. The judge saw proposed answers, which favours the pictures. | `questions/2026-12-23-two-pillars.md` |
| 12-23 | Does the run reader name tricks right on 8 new runs, marked by a judge? | 57 listed, 56 marked, all real (predicted 97%). Flips 56 of 56, twists 52 (93%, predicted 94%), names 41 (73%, 60 to 83%; predicted 78%). High confidence: 29 of 36 names (81%, predicted 88%). A-twist was right on 1 of 5. | `questions/2026-12-23-learning-from-the-judge.md` |
| 12-23 | Which variations make a judge raise a trick? | 58 tricks on the French scale: 41 kept the table value, 10 raised by 0.2 to 0.5, none lowered, 7 had no value. Landing on a block was raised on 7 of 11, other tricks on 3 of 40 (exploratory, best of seven splits). Fields were proposed and rarely touched, so no accuracy is claimed for them. | `questions/2026-12-23-learning-from-the-judge.md` |

Pages are under `docs/science-superpowers/` unless the path starts with `docs/`, `paper/`, `data/` or `benchmarks/`. Before December only the rows marked "pre-registered" had a protocol committed before the run. In December each run had its question and predictions first, except the comparison with the 3D scenes and the name backtest of 12-22.

## Mistakes that cost something, and what changed

- **A perfect score on training clips** (03-23): the first network got 89 of 89, but it was trained on those same 89 clips. No later page uses the number. Do not quote it.
- **Benchmark clips inside the training set** (found 04-12): the exact-name dataset builder added the test clips by default. A filter now refuses them in code (05-15).
- **A decoder tuned on its own test names** (found 05-15): bonuses had been set by hand on the 13 benchmark tricks. A blind set showed the damage was small, 1.5 points. New rules are now checked on names they were not tuned on.
- **Rate-limit errors scored as wrong answers** (04-09, found 12-22): three of the seven Qwen rows of the paper's main table are error replies, and the table says zero errors. Not fixed yet.
- **A broken yardstick** (found 07-12): every score until then used gold labels that differ from two Claude readers on about 17% of flips and 35% of twists. In October most of it was traced to our own join between names and the FIG table, not to Parkour Theory's names.
- **Dive degrees read as flips** (found 10-25): the name parser read "360 dive roll" as one flip, and 45 of its 380 flip counts came from that rule. Fixed 10-27.
- **A scoring script that could not run** (found 10-27): it imported a module that did not exist, and its test hid that by faking the module. Fixed 10-28.
- **A skeleton for nobody** (found 11-04): with no person detected, the pose tool fitted a body to the whole frame, on 9.9% of the corpus. It also gave a false gain, 4 of 12, in the first version of the selector test. The detector now runs first.
- **No constant answer in the first report** (11-04): the counter's 22 of 47 on twists looked fair until "always zero" was found to score 36. Constants are now always shown.
- **A queue builder that printed blind answers** (fixed 11-05): the script that prepares the blind clips wrote the answers on screen. I found no record of whether anyone saw them.
- **Skeletons kept on one disk** (11-21): the Linux system on the PC was wiped and the clean skeletons with it. They were rebuilt and the result checked, but the old-skeleton arm can no longer be rerun.
- **A training set where everything is a flip** (found 11-26): 295 clips of 1,503 are not flips and no label could say so. Every model since that manifest learned from it. Fixing it gave the only gain of the autumn on the CueModel.
- **A reply limit too low for a thinking model, first time** (11-26): with 1,024 tokens Claude's reply came back empty. The limit was raised for that probe only, and the same mistake cost 25 calls on 12-20.
- **A spending cap met in the middle of a run** (11-26): the label check stopped at 549 clips of 1,474. No later page reports a result.
- **A silent fall back to the CPU** (11-28): 36 dives were posed on the processor because the graphics libraries were not loaded. The job now stops if the card is not used.
- **Work left on unpushed branches** (October, found 12-22): about ten experiments sit on one laptop, and the November pages do not mention them.
- **A flip formula that shrank under a lean** (12-16): a twisting double read 1.77 turns. Found because the hand-made scenes were set aside as a check on the counter. Now a test.
- **A search command that returned nothing as written** (12-17): one arm of the second naming run was not tested as designed. Found afterwards in the transcripts, corrected on the published page. Now every command of a skill is run exactly as written before a run.
- **A reply limit too low for a thinking model** (12-20): 25 of 49 paid calls came back empty, three times each. Now a hard clip is tried first and an empty reply is not retried.
- **My own reading of a name** (12-16): Back Double Full-In Full-Out has three twists, not two. Truth read from names needs the owner's check.
- **Work kept in a temporary folder** (12-19): the system cleared it after three days. Nothing published was lost. Work now lives in a durable folder.
- **A crop that followed the wrong person** (12-21): the first athlete picker locked on the crowd or a cameraman on 2 clips of 20. Found on contact sheets before any paid call; the athlete was marked by hand on those two. Crops are looked at before a run.
- **An old catalogue in the reader's folder** (12-22): the naming readers searched a copy without 266 newer moves, so 6 of the 49 Construct names could not be found. Found before the next run, when its answers were checked against the catalogue. Now that check runs first.
- **No constant answer on the leaderboards** (found 12-22): the November rule was forgotten. "One flip, no twist" for every clip gets 26 of 35 twists on Construct and 9 of 20 on the FIG tricks. It now has its own row.
- **A crop on the wrong person that the check missed** (12-21, found 12-22): on c21 the sheets follow a man filming during the flight. All Opus 5.6 readings and the skeleton share that crop.
- **A wrong score in the points table** (found 12-22): Aerial was 1.2, officially 1.4, and five official tricks were absent. Corrected against the 2025 table. The scorer also counted failed tricks; it no longer does when told a trick failed.
- **Agents sharing one scratch folder** (12-22): readers overwrote each other's enlarged pictures. They noticed and redid them. Each agent now uses its own file names.
- **"Never seen" said too much** (found 12-23): the full runs of the listing tests were new to the readers that listed them, but other AI judges had read the same videos the day before to score their difficulty. The agents share no memory. The page and the paper now say "new to these readers".
- **A closed report opened by an audit agent** (12-23): an agent reading the project's history printed the July summary of the blind set, against its instructions. It holds total scores only. None is used in the paper or for a choice of method.
- **An example that may have become an answer** (12-23): the page of words given to the run readers used "touchdown raiz cork" as its example of a full name. On the owner's own run the list then said "touchdown raiz cork" for a speed step cork. No touchdown raiz was in the run. The example is removed from the page for the next readers.

## What is not known yet

- Whether any strategy names complex tricks: the hardest Construct clips are the least read.
- Whether another twist prompt, or several readings voted, does better than the one tried on 12-21.
- Whether the panel of three beats Opus 5.6 alone: one clip of difference on each set.
- Anything about whole runs, high frame rates or several cameras: no such data is labelled yet.
- How faithful Parkour Theory's reconstructions are to their videos.

## Credit

Parkour Theory, for the catalogue, the clips, the Construct scenes and their source videos.
