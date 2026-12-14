# Can Claude name a parkour trick by reading the clip frame by frame? (2026-12-14)

**Status: exploratory, 12 scored clips.** The method, the scoring code and the predictions are committed before any scored clip is read.

**Research question:** given one Parkour Theory clip outside the blind queue, does a Claude reader that follows the `name-trick` skill give the site's name for the trick, out of the 1,837 names of the catalogue?

## Why now

- The owner asked on 2026-12-14 to try Claude as the main reader of PKVision: break the movement down frame by frame and name the trick, with a skill and a workflow, on his subscription.
- The same day, on his five own clips, a Claude reader that picked the trick window itself and read 24 crops of it got 9 of 10 twist counts (`probes/2026-12-14-orientation-reader-results.md`, a smoke test).
- Naming has never been measured here. The November probes told the models not to name the movement.

## Hypotheses

- H0: the catalogue name is out of reach: the final answer is the exact name on 2 clips of 12 or fewer.
- H1: the final answer is the exact name on 4 clips or more, or the right name is among the three given on 6 or more.

## Clips and truth

- **Population:** the 1,622 clips of `data/v5_attribute_training/attribute_manifest.json`, minus the 36 clips of the blind queue, minus the clips whose file name matches no catalogue entry: 1,574 clips.
- **Sample:** 4 clips in each of three groups by the manifest's twist label (none, a half or one, two or more), 12 in all. Seeded draw: `scripts/probe_trick_namer.py sample`, then `pick` on the machine that holds the clips. The clips are copied under neutral names in a shuffled order and the table of names stays sealed until every answer is written.
- **Truth for the name:** the catalogue entry that the clip's file is named after. Its other names count as exact.
- **Truth for flips, twists and direction:** the manifest labels. They come from a name parser that the project's own notes put at about 17 % wrong on flips and 35 % on twists, so these three scores are secondary.
- **Unscored:** four clips of the owner found on his PC, with no recorded name, go through the same steps. Their answers go to the owner for a yes or no.

## Method under test

`.claude/skills/name-trick/SKILL.md`, as committed with this page:

1. a sheet of 24 frames of the whole clip, from which the reader picks the trick window and a box around the athlete;
2. 24 crops across that window, read one by one, with a line of notes per frame;
3. up to two closer looks at the frames where the body turns;
4. the phases (take-off, flight, contacts, landing) and the counts of flips and twists;
5. a search of the catalogue by words, and a look at each candidate's definition and neighbours;
6. an answer with one name, two alternates, and the reader's own free name.

Readers are Claude Fable 5.2 agents started fresh. They work in a folder that holds only the skill, the two scripts, the clips, and the catalogue without its links and video addresses. No web access is used.

**Workflow.** Two independent readers, A and B, read every clip, in batches of four clips (three scored, one of the owner's). Where A and B differ on the name, the flips, the twists or the direction, a referee agent gets both answers and the frames, looks again and writes the final answer. Where they agree, the final answer is A's. At most two agents run at once.

## Scores, fixed in code

`scripts/probe_trick_namer.py score`, tested in `tests/scripts/test_probe_trick_namer.py`:

- **exact:** the first name is the truth entry;
- **top 3:** the truth entry is among the three names;
- **one step:** the answered entry is a prerequisite or a subsequent of the truth entry in the catalogue, or the other way round;
- **flips, twists, direction:** equal to the manifest label.

Reported for A, B and the final answer, by twist group, with the number of clips where A and B agree.

## Predictions, written before any reading

- **Final answer:** exact on 3 of 12, top 3 on 5 of 12, exact or one step away on 6 of 12.
- **Single readers:** exact on 2 or 3 of 12 each. A and B give the same name on 5 of 12.
- **By group:** exact on 2 of 4 without twist, 1 of 4 with a half or one twist, 0 or 1 of 4 with two or more.
- **Against the manifest (final):** flips 9 of 12, twists 7 of 12, direction 10 of 12.
- **Referee:** it adds at most one exact name over the better single reader.
- Low confidence: nothing like this has been run in the project.

## What counts as an answer

- **Worth a larger measurement** (about 100 clips, with the agreement of two readers used as a confidence signal) if H1 holds.
- **Not a namer in this form** if the final answer is exact on 1 clip or none and the top 3 holds the truth on 3 or fewer. The counts could still be worth measuring on their own.
- Anything in between is reported as it is.

## Limits

- 12 clips: one clip is 8 points. This ranks nothing.
- The sample over-represents tricks with two twists or more: 4 of 12, against 3 % of the population.
- The names follow one site's naming. A right description under another name scores as a miss; the free name and the frame notes are archived so the owner can judge.
- Many of the 1,837 names differ by one detail, so the exact score is strict.
- Readers go through four clips in one context. The skill used on a single clip starts from a fresh context.
- One plumbing check ran before this commit, on one of the owner's unnamed clips, to see that the commands work. After it, `crops` was fixed to create its output folder, and the skill's wording was made clearer on two points: counts are in whole turns to the nearest half, and a close look does not need every frame read. No scored clip had been read.
- The method costs minutes and tens of thousands of tokens per clip. It is not a real-time reader.

## Cost

The owner's Claude subscription only: at most 10 agents, about 3 million tokens (the plumbing check used 97,000 for one clip). No paid API. The PC is used only to copy the 12 clips.
