# Does a body model run on video give a skeleton good enough to count twists? (2026-12-21)

**Status: exploratory.** Committed before any skeleton from this run is read.

**Question:** on the 20 tricks of `benchmarks/fig_tricks_v1`, how many twist counts are right when the twist is counted by geometry on 3D joints from NLF (Neural Localizer Fields, Sárándi and Pons-Moll, NeurIPS 2024, open weights for research), instead of read by Gemini?

**Method, fixed here:**
- Input: the athlete crops of the twist pass, every source frame, 384 pixels.
- Body model: `nlf_l_multi_0.3.2`, one frame at a time. Each frame is given in four image rotations (0, 90, 180, 270 degrees), because body models are weak on inverted people; the joints are turned back, and one rotation per frame is picked by the smoothest path through the clip that also has low model uncertainty. No weight is tuned on the FIG clips.
- Flight: the take-off and landing frames Gemini wrote in the twist pass, widened by 0.04 second on each side.
- Count: the functions of `scripts/probe_construct_rotation.py`, unchanged: the trunk's somersault axis over the flight, then the turn of the shoulder and hip line about the trunk relative to that axis, rounded to the nearest half.
- Strategy `gemini-helium_video+nlf-twist`: the first Gemini reading with its twist replaced. Scored by `scripts/benchmark.py`.

**Predictions:** 13 of 20 twists. Of the 9 tricks with no twist, 7 right. Of the 4 doubles and triples, 2 right. Flips from the same skeleton: 14 of 20.

**Rule:** 18 of 20 or more, build on it. 15 to 17, better than Gemini alone (14) but needs fresh labelled clips to be believed. 14 or fewer, this body model as used here does not solve it.

**After this first score** every change is development on clips already seen, and is reported as such. A claim then needs clips nobody has scored.

**Limits:** 20 tricks. The flight window comes from a model reading. NLF weights are for non-commercial research. Runs on the owner's PC, no clip leaves his machines. Footage: FIG and FISE.
