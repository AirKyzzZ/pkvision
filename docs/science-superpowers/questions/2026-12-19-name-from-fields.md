# Given the same reading, does a better naming step find more names? (2026-12-19)

**Status: exploratory, a development check on clips already seen.** Committed before the namer is run.

**Question:** the control readings of the second run (K, Fable 5.2) gave the site's exact name on 3 of 12 clips. If Claude Opus 5.5 gets only those written readings (fields and frame log, no video, no name) and names them with `.claude/skills/name-from-fields/SKILL.md`, how many exact names come out?

**Why:** the owner asked on 2026-12-19 to work with Opus 5.5 on the best harness for the reference name. Naming from a written reading costs a small fraction of reading frames, and it separates two questions: what the reader saw, and what name fits what it saw.

**What is new in the naming step:** the catalogue's 80 most common name words with their simplest definition (`vocabulary`, generated from the catalogue, no clip involved), the rules for putting names together, the list of starting moves per obstacle, the class-limited search that failed in the second run, and a last step that splits candidates on one required fact each.

**Scoring:** `score`, unchanged, against the site's name: exact, truth among the three names, one step away. Compared with K's own names on the same clips (3 exact, 5 among three).

**Predictions:** 4 exact (one more than K), truth among the three names on 7. A gain of 3 exact names would be worth a test on fresh clips; less cannot be told from noise. The readings cap the result: where the reading has the wrong twist count, no naming step finds the name.

**Limits:** I know the 12 names and wrote the skill knowing them. Its examples use other entries and its word list comes from the catalogue alone, but this is not a test on unseen clips. One namer, 12 clips.

**Cost:** one Opus 5.5 agent, text only, expected under 0.3 million tokens.
