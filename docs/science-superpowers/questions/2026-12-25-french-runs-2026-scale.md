# Do the lists follow the official French marks on three more events?

Written before any reader has seen these runs. The official marks were known to the person who wrote this, not to the readers.

**Why.** On ten runs of the 2025 championships the list was 4.97 off the official difficulty and always too low (`2026-12-25-french-championship-runs.md`). Two questions stay open: does a fixed correction learned there hold on other events, and does the composition line hold on the scale of 9 points that is in use since December 2025?

**Runs.** Fifteen men's runs, y1 to y15, by eleven athletes of 18 or older: six from the championships of June 2026, six from an event of March 2026 and three from December 2025. The names were given by the author, who watched the clips and knows the athletes, and matched to the official results. 29 clips were found. Left out: four under 18, three that the author did not recognise, three clips of one athlete with one mark, two clips that hold two athletes, one with a hidden cut, one of 17 seconds. The names stay out of this repository.

**Known limits.** Some athletes appear at two events, and four also appear in the ten earlier runs. The author did not mark these runs and was not on the panel of any of the three events (said on 25 December, before the scoring). The video may be cut close to the first trick. We assume that the one published mark belongs to the run in the video. The clips are shorter than most earlier ones and the marks lie close together, so the average is a strong rival: 3.66 off for difficulty, 0.54 for composition.

**Readers.** Same as for x1 to x10.

**Measures** (scorer sha256 db3014e4452dfce1, official marks 775dd48fdfad45f2).
1. Rank correlation between the five best tricks and the official difficulty, with a permutation test on one side.
2. The sum of the five best tricks plus 3.45, the middle of the ten gaps of 2025, against the average of the fourteen other runs.
3. The sum as it is.
4. Composition: the line fitted on the runs that the author marked (0.145 for each point of difficulty, minus 0.52), rounded to a quarter, against the average.

**It holds if** the rank correlation has p < 0.05 and measure 2 comes closer than the average.

**Predictions.** Rank correlation 0.55. With the correction 3.8 off, so not closer than the average. As it is, 5.3 off and 4.5 too low. Composition 0.9 off, not closer than the average.
