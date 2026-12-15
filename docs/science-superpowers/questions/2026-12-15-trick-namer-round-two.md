# Does a denser reading or the catalogue's own vocabulary name more tricks? (2026-12-15)

**Status: exploratory, 12 fresh scored clips, three methods, one reader each.** The methods, the scoring code and the predictions are committed before any of these clips is read.

**Research question:** on 12 fresh Parkour Theory clips, does one of two changed methods give the site's name on at least 3 clips more than the method of the first run, each read by one fresh Claude reader?

## Why now

- The first run (`probes/2026-12-14-claude-names-the-trick-results.md`) gave the exact name on 3 clips of 12. The misses were on what comes before the flip (cast, kong, glitch, safety) and on the twist count.
- The owner asked on 2026-12-15 for a second run that sets several methods against each other, on his Claude subscription, and offered to say himself which trick each clip shows.

## The three methods

- **K, control:** `.claude/skills/name-trick/SKILL.md`, unchanged since the first run. 24 crops spread over the trick, up to two close looks, a free search of the catalogue.
- **D, dense:** `.claude/skills/name-trick-dense/SKILL.md`. Two passes on sheets of consecutive frames, with no frame skipped up to 48: the approach, then the flight. The naming step is K's. It changes what the reader sees.
- **G, glossary:** `.claude/skills/name-trick-glossary/SKILL.md`. K's frames, then the name is built from the catalogue: the class of obstacle, the base move of the approach picked from the list of that class (`glossary`), a search limited to that class (`search --type`), and each pair of near names settled by one fact checked on the frames. It changes how the name is found.

## Hypotheses

- H0: neither D nor G gives the exact name on 3 clips more than K, and neither is right on 3 twist counts more than K.
- H1: D or G beats K by 3 exact names or more, or by 3 twist counts or more.

The bar is 3 because the two readers of the first run, with the same method and the same clips, were 2 exact names apart. A gap of 2 or less cannot be told from one reader to the next.

## Clips and truth

- **Scored clips:** the next four clips of each twist group in the seeded order of the first run, the twelve already used left out (`pick --seen --start 13`). They are copied as t13 to t24 and the table of names stays sealed until every answer is written.
- **The owner's four clips** (o1 to o4) go through the three methods too.
- **Truth for the name:** the catalogue entry the file is named after, as in the first run.
- **Truth for flips, twists and direction:** the owner's own labels, given on a page that shows the clips under their neutral names (`score --labels`), for every clip he labels before the scores are computed. The manifest labels are reported next to them. If his labels come after the scores, the counts against them are reported as read afterwards.
- The twist comparison of the hypotheses uses the owner's labels over all the clips he labelled, the twelve and his four. Without his labels it uses the manifest over the twelve.

## Workflow

Each method reads the 16 clips in four batches of three sampled clips and one of the owner's, one fresh agent per batch, 12 agents in all, two at a time. No second reader and no referee: the first run showed that two readers agreeing says nothing about the name. Readers are Claude Fable 5.2 agents in a folder that holds the skills, the two scripts, the clips and the catalogue without its links. No web access.

## Scores, fixed in code

`scripts/probe_trick_namer.py score`, as in the first run (exact, truth among the three names, one step away, flips, twists and direction against the manifest), plus the counts against the owner's labels. Reported per method.

## Predictions, written before any reading

- **K:** exact on 2 of 12, truth among the three names on 3.
- **D:** exact on 2, among the three on 4. Twists against the manifest: 7 of 12, against 5 for K.
- **G:** exact on 3, among the three on 5.
- **H0 holds:** no method is 3 exact names ahead of K. On twists against the owner's labels, D is ahead of K by 1 or 2, not 3.
- **The owner's four clips:** the three methods give the same name on 2 of 4.
- **The owner against the manifest:** his twist count differs from the manifest's on 3 or 4 of the twelve.
- **Cost:** D is the cheapest per clip, G the dearest.
- Low confidence on all of it.

## What counts as an answer

- **A method that clears the bar** becomes the skill and gets a measurement on about 50 clips with one reader.
- **If none clears it** and every method stays at 3 exact names or fewer, reading frames is not adopted as a way to get the site's exact name. What each method fixed or broke clip by clip is reported as leads, and the counts against the owner's labels are reported on their own: they are what a judge needs first.
- Anything else is reported as it is.

## Limits

- 12 clips and one reader per method: the gap between two readers of one method is as large as the gaps expected between methods. Only a large gap means something, hence the bar.
- D and G were written after reading the misses of the first run. They are tested on clips nobody has read.
- The owner's four clips were read in the first run by other agents, and those answers were seen when D and G were written.
- The same seeded order gives the same over-weight of tricks with two twists or more as the first run.
- The names follow one site's naming, and the exact score is strict.
- The labelling page was given to the owner before this commit. It shows no name and no answer.

## Added on 2026-12-15 at 14:38, before any answer was written

The owner sent his labels for his four clips and for eight of the twelve sampled clips, under their neutral names. Three points follow from what he wrote, and they are fixed here before the table of names is opened.

- **Two clips do not show the trick.** On t20 and t22 he wrote that the crop follows the wrong person or cuts the trick, and he gave no counts. The scores are still reported on all twelve and the bar of the hypotheses applies to all twelve. A second line leaves out every clip he flags this way, as a reading aid.
- **Direction is not compared with his labels yet.** He wrote `forward` for a gainer, which is the way the athlete travels. The skills and the manifest use the way the rotation starts, `backward` for a gainer. The direction counts against his labels are printed but not read until he says which he meant. The hypotheses do not use direction.
- **His own names carry no score.** They are his words, not the site's. They are set side by side with the site's name and each method's answer.

## Added on 2026-12-15 at 14:50, before any answer was scored

Two answers were written by then. None had been opened and the table of names was sealed.

Asked which direction he meant, the owner answered that the reader has to understand the direction, the entry (bar, wall or other) and the context of the trick. His single direction answers mix the two meanings: forward for a gainer, side for a wall side full. So:

- the labelling page now asks three things in place of one: the way the flip rotates, the way the body travels, and what the trick starts from;
- `score --labels` compares the readers' `direction`, which the skills define as the way the rotation starts, with his `rotation` answer only. His earlier single answer is not used;
- the three skills of this run have no field for the travel or for the entry. What the readers wrote about them in `takeoff` is set side by side with his answers, with no score. Giving these their own fields is the next change to the skill, whatever this run shows.

## Cost

The owner's Claude subscription only: 12 agents, at most 4 million tokens. If the cap is reached the run stops and what is written is reported. No paid API. The PC is used only to copy the 12 clips.
