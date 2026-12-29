# Fifteen French championship runs, old notes against new

**Withdrawn the same evening, before any reading and any marking.** The claim below that the author never marked these runs is wrong. On 26 December the author corrected our list on exactly these fifteen runs (`2026-12-26-prelabelled-runs.md`). They have seen the old list, so the runs are not blind and the old arm would be favoured. The mistake was found while the page was being prepared. A new plan with other runs replaces this one.

Written on 2026-12-29, before any reader has seen these runs with the new notes and before the author marks them.

**Question.** On the five French runs of 28 December the reader listed every trick but gave the right name to 57%. Do the corrected notes and the glossary of 207 tricks give more right names on runs that the author marks blind?

**Data.** The fifteen French championship runs of June 2025 to June 2026 that have official marks and that the author has never marked: five from Rennes 2025, three from Thouars 2025, two from Rennes 2026, five from Bourges 2026. All that are left are taken, none is chosen. The videos are public and were downloaded again today; they stay out of the repository.

**Two arms on the same runs.**

- *New:* two readers and a settling one where they differ, with the guide, words, checks and glossary of today.
- *Old:* the lists sealed on 25 December, three readers and a settling one, with the guide of that day and no glossary. The author has never seen them.

The arms differ in the notes, the glossary and the number of readers, so a difference cannot be given to one of these alone. On four French runs already marked, the old lists have 13 of 22 names and the lists of 28 December 11, so the old arm is not weak.

**Score,** by `score_e.py`, tested on the batch of 28 December. A trick is *listed* when a trick of the list lies within 1.5 seconds. A small move from 2.5 seconds before to 1.5 after counts as *seen*. A name is right when it has the same row in the French table; names of the author outside the table are compared by hand with the arms hidden. Then every disagreement is checked on the video, and unclear ones go to a two-name page. The first row stays the official one.

**Primary comparison.** Right names in the new list against the old list, on all tricks the author marks, exact two-sided test on the tricks where they differ, p < 0.05.

**Prediction.** About 85 tricks. Listed 93%, seen 97% in the new arm. Right names among the listed ones: 65% new, 58% old. More gains than losses, probably not significant. Below 57% in the new arm, the notes and glossary have not helped on French runs.

**The body alarm is not used,** since it failed on phone recordings.

**Hashes.**

- `GLOSSARY.md` `4686c3c0e87f77d2adef6fb31c63fdaab5fb4997fad9ca26bcac0d9b9adcec31`
- `GUIDE.md` `9d4fa7f847e120812f0ff8098b9a48a6aa11af25a425c29491497dc713fd795f`
- `WORDS.md` `3a1b2fd8d40796ac61940cfb4e87bb25d31ad2fcdce96970dcb8f215116a827c`
- `CHECKS.md` `77a75008254c0d30f1886f53462bda1b54f62aebfd8ec0d45aef849becd6adf8`
- `score_e.py` `da4a4818ad88c1181aedb37929fd79440ae80a17c5c34245ed4ff7dda67a1423`
- `reads_x_raw.json` `9125763872786e319cd9dceb294ade59fd682a3e9bcc3a11a48af5f8a9fb7632`
- `reads_y_raw.json` `b7af639aad4014d8b98bf852f5eebdd1688c96f82e4927dcc5f239e50d56ee36`
