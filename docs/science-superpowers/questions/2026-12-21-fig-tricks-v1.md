# How do two video readers do on tricks from real competition runs, against a judge's labels? (2026-12-21)

**Status: exploratory.** Committed before any of these clips is read.

**Question:** on the 20 tricks the owner marked in four FIG freestyle runs, how many flips, twists, rotations, travels and starting points do `google/gemini-helium` (reasoning effort medium) and `qwen/qwen4-35b-a3b` get right, each given the whole clip slowed ten times and the prompt used on the Construct clips?

**Why:** this is the first truth that comes from a judge and the first footage from a real competition: broadcast video at 25 or 50 frames per second, a camera that follows the athlete, corks and twisting doubles. The Construct truth was my reading of names.

**Clips and truth:** `benchmarks/fig_tricks_v1/manifest.json`. 11 of the 20 tricks have a twist, 4 have two flips. The runs are not fully labelled: the owner left out connecting moves, so this scores the tricks he marked, not whether a reader finds every trick of a run.

**Scores:** `scripts/benchmark.py`: flips, twists, rotation, travel, start. Names are in the owner's words and the readers have no catalogue, so names are shown side by side and not scored beyond a word-for-word match.

**Predictions:** Gemini: flips 15 of 20, twists 9, rotation 16, travel 12, start 11. Qwen: flips 12, twists 5, rotation 13. The triple cork and the triple full are counted short by both.

**Limits:** 20 tricks from four runs, one reading each. The owner's cork counts follow his convention (one flip). Clips are cut 1.5 seconds before the marked start, which may or may not hold the whole approach.

**Cost:** OpenRouter, cap 1.50 dollars for Gemini and 0.10 for Qwen.
