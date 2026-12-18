# Does the fields reader keep the counts, and does the model matter? (2026-12-18)

**Status: exploratory, a development run.** The 16 clips are the ones of the second naming run. The skill under test was written after their answers and the owner's notes on them had been seen, so nothing here measures it on clips nobody has read. The predictions below are committed before any clip is read.

**Research question:** with the same skill (`.claude/skills/read-trick/SKILL.md`) on the same 16 clips, are Claude Fable 5.2 and Claude Opus 5.5 at least 3 clips apart on flips, on twists or on exact names?

## Why now

- The second run (`probes/2026-12-15-trick-namer-round-two-results.md`) dropped the site's exact name as the target and promised a reader that reports what the trick starts from, the travel and the rotation as separate fields.
- The owner asked on 2026-12-16 to build the judge on a frontier Claude model, and named Fable 5.2 and Opus 5.5. Which of the two reads better has not been measured.

## Arms

- **F:** `read-trick`, read by Claude Fable 5.2.
- **O:** `read-trick`, read by Claude Opus 5.5.
- **Reference, not run again:** K of the second run, the control skill read by Fable 5.2 on the same clips: flips right on 9 of 10 and twists on 7 of 10 against the owner, exact name on 3 of 12.

Each arm reads the 16 clips in the four batches of the second run, one fresh agent per batch, 8 agents in all, two at a time. Each reader works in a folder that holds the skill, the two scripts, the clips and the catalogue. No web access.

## Truth and scores

`scripts/probe_trick_namer.py score --labels`, unchanged.

- **Flips and twists:** the owner's labels on the 10 clips he gave counts for (his four and t13, t16, t17, t18, t19, t21). These decide the hypotheses.
- **Names:** against the site's name on the 12 sampled clips, reported as before.
- **Rotation, travel, entry:** against the owner's answers for every clip he has labelled when the scores are computed. At this commit he has given none of the three. If they come later they are scored then and reported as read afterwards. Until then the readers' answers are listed next to his notes.
- t20 and t22, which he flagged as not showing the trick, are reported with and without.

## Hypotheses

- H0: F and O are within 2 clips of each other on flips (of 10), on twists (of 10) and on exact names (of 12).
- H1: they are 3 or more apart on one of the three.

Second reading, no hypothesis: F against the reference K. A drop of 3 or more on flips or twists would say the longer skill costs counts.

## Predictions

- **F:** flips 10 of 10 (the rule on butterfly twists fixes the one miss of the second run), twists 7, exact names 3, truth among its three names on 5.
- **O:** flips 9, twists 6, exact names 2, among its three on 4.
- **H0 holds.**
- **Travel on IMG_2537**, where the owner notes a forward jump and every reader of the second run saw none: at most one of the two arms writes `forward`.
- **Approach on IMG_2882**, where the owner notes a scoot: neither arm writes scoot.
- **Entry:** both arms write `wall` on t13 and t19 and `vault or obstacle` on t18.
- **Cost:** O costs fewer tokens per clip than F.
- Low confidence on all of it.

## What each outcome changes

- **H1 for one model:** that model reads the fresh test that follows. The other is dropped from it.
- **H0:** the cheaper of the two reads the fresh test, and the other is kept for a second opinion on the clips where the first is unsure.
- Whatever the outcome, the skill is only measured for real on clips it was not written after.

## Limits

- A development set of 16 clips, 10 with the owner's counts, one reader per arm. Two readers of one model and one method were 2 exact names apart in the first run, hence the bar of 3.
- The two models may also differ in how many frames they choose to look at. The skill fixes the steps, not the effort.
- The owner's counts follow his conventions (a butterfly twist has no flip, a cork has one). The skill now states the first.

## Cost

The owner's Claude subscription only: 8 agents, at most 3 million tokens as the tool reports them (the summed size of the readers' contexts). If an account refusal interrupts the run, the finished answers are kept and the rest is relaunched once. No paid API, no PC.
