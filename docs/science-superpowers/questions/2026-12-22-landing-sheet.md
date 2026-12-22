# Can Opus 5.6 say how a trick was landed? (2026-12-22)

**Status: exploratory, 20 tricks.** Committed before any clip is read for this question.

**Why:** both codes take points for landings and faults, and the scorer needs them as events. No reader has been scored on landings yet, and in the run test the AI judges almost never reported a trick as missed.

**Clips:** the 20 tricks the owner labelled in four FIG runs, under new neutral names in a shuffled order. Readers have seen these clips before for names and counts, never for landings, and each reader here is a fresh agent. **Truth:** the owner's one word: clean 12, hands down 5, step or hop 2, fall 1. The label page gave no definition of the four words; the ones the readers get are mine.

**Method:** three independent readers, four clips per agent. They list events with frame numbers from the neutral list of the scorer, then choose the word. The answer is the majority; if all three differ, the first reader.

**Reported:** exact word on 20 beside the constant answer "clean" (12), faults found among the 8 that are not clean, false alarms among the 12 clean ones, agreement between readers.

**Predictions:** 14 of 20 exact, 6 of 8 faults found, 3 false alarms of 12.

**Limits, before the run:** one judge's word, no second judge; the clip stops 0.75 second after the marked end, so a late step can be cut off; 20 clips can show a large failure, not a small gain.

## Results (2026-12-22, 20 tricks)

| | Exact word | Faults found, of 8 | False alarms, of 12 |
|---|---|---|---|
| Majority of three | **15** | 7 | 2 |
| Each reader | 15, 15, 14 | 7, 6, 7 | 2, 1, 3 |
| Always "clean" | 12 | 0 | 0 |

Against the constant answer the majority is right alone on 5 clips and wrong alone on 2 (p = 0.45), so 20 clips do not prove a gain. Predicted: 14 exact, 6 faults found, 3 false alarms.

- **Hands on the ground are seen:** 5 of 5.
- **The errors are about intent and about words, not about sight.** On four of the five misses the readers describe a hand or a roll and say it may be chosen: a backward roll out of a big drop called a fall (owner: clean), hands used to turn (owner: clean, and step or hop), a floor move straight after the landing (readers: clean, owner: step or hop).
- **The fifth is the only fall.** The readers saw a hand touch before the feet, then both hands carrying the weight, and wrote "hands down".
- **Three readers are not three opinions:** they agree on 17 of 20, wrong answers included.
- **What it costs:** calling a chosen roll a fall takes 5 points in the French code. The sheet needs a separate box, "chosen or saved", before any score is trusted.

## The owner looked again (2026-12-22, ten landings)

Five clips where he and the readers differed and five others, mixed, under new numbers. He gave a word, chosen or save, and the points he would take off in the French code. He was not told which were which.

- **One judge's word moves:** 6 of 10 match his first label. A fall became hands down, two hands down became clean, one became a step or hop.
- **Against his new words the readers are right on 3 of 10, not 5.** Hands on the ground are often a chosen exit: a macaco, a turn, a roll out of a hard trick.
- **The amounts were far off.** He takes 0 on six clips and 0.1 to 0.5 on the other four. The events the readers wrote, put through the French mode, took 1 to 2 points for clean rolls, 8 to 11 for the macaco and 31 to 32 on two saves, because "a hand touched before the feet" was scored as a crash.

**Changed:** hands that save cost 0.1 to 0.5 in the French mode instead of 1; an event can be `chosen` and then costs nothing; the readers' method explains chosen and save, and keeps `no_feet_first` for crashes.

## Second reading, with the new method (predictions before the run)

Same 20 clips, three fresh readers each. The method was written from ten of them, so this can only show whether the distinction can be read at all, not how well it works on new clips.

- Truth: his new answers on the ten, his first label on the other ten.
- Reported: exact word, chosen or save on the clips where something touched, and the points taken off against the middle of his range, beside the answer "always 0", whose mean error on the ten is 0.09.
- Predictions: 8 of 10 words on the ten, 7 of 10 on the others; mean error 0.15, so not better than always 0.
