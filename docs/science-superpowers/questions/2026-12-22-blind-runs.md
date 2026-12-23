# Does the panel of three hold on competition runs nobody has labelled? (2026-12-22)

**Status: frozen before any reader saw a clip and before any label exists.** The rule is the one frozen on 12-21.

**Question:** on the 10 FIG runs the owner has not labelled, how often are the flips and twists of the panel equal to the owner's label, against Gemini alone and Opus 5.6 alone?

**Finding the tricks:** a trick is proposed wherever the trunk of the NLF skeleton is upside down. The settings are chosen on the 4 labelled runs only (20 tricks), for recall first. Rolls and handstands will be proposed too, and the readers may answer "no trick".

**Reading them:** Opus 5.6 on one sheet of numbered crops, Gemini Helium on the clip, the skeleton count over Opus's flight marks. Twist = median of the three. Flip = Opus.

**Labels:** the owner labels each proposed window from the video, without seeing any reading. The predictions are committed before the page is sent.

**What counts:** paired comparison on the same tricks, panel against Gemini and panel against Opus. Discordant clips are reported as counts. The panel only counts as better than Opus alone if it fixes clearly more than it breaks; one or two clips decide nothing.

**Limits:** tricks the finder misses are not in the test, so the owner is also asked to note missed ones. Same event type and similar athletes as the FIG tricks. Credit: FIG and FISE.

## Settings, fixed on the 4 labelled runs

Trunk more than 110 degrees from upright for 0.12 to 1.2 seconds, gaps under 0.45 second joined, at least 0.4 turn of the trunk. This finds 20 of the 20 labelled tricks among 43 windows. On the 10 unlabelled runs it proposes 119 windows. Claude looked at nine small frames of each and kept the 52 that show a flip in the air, leaving out rolls, cartwheels, logos and lost tracking. 40 of the 52 are drawn with a fixed seed: `benchmarks/fig_blind_v1/clips.json`. A clip runs from 0.8 second before the trunk is upside down to 0.6 second after. Clips where the tracker loses the athlete stay in: that is a fault of the system.

Opus 5.6 gets the prompt of the FIG tricks, plus one line for windows with two moves. Two agents, 20 clips each. Gemini Helium gets the clip slowed ten times with the prompt of its first reading, cap 2 dollars.

## Predictions

- Share of twists right against the owner's label: panel 80 %, Opus 75 %, Gemini 72 %.
- Share of flips right: Opus 88 %, Gemini 85 %.
- The panel fixes more of Gemini's twists than it breaks. Panel against Opus: no clear difference.
- H0: the panel is not better than Gemini on twists.

## Sealed predictions (2026-12-22, before any label)

All 40 clips are read by the three readers. The file stays out of the repo until the owner has labelled, so no answer is seen by accident. Its sha256 is `9a69d63f70adead6c36aa7ae5da1e5340f9b22ee7b0e9968fc713eab4c870224`. `scripts/score_blind_runs.py` was written before any label and refuses any other file.

Known from the readings alone:

- All three readers give the same twist on 26 clips.
- **The panel's twist differs from Gemini's on 4 clips and from Opus's on 6.** The comparison between readers cannot be settled here: even 4 wins out of 4 is p = 0.125 on a two-sided sign test. What the test gives is how often each reader is right on clips nobody chose for being hard or easy.
- The panel gives a twist on 16 of the 40.
- Clips b18 and b22 come from the same run and share 17 frames.

Cost: 1.21 dollars for Gemini, about 265,000 tool-reported Claude tokens for Opus.
