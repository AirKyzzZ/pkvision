# Results: the video skeleton against Parkour Theory's Construct skeletons (2026-12-22)

**Status: descriptive.** No prediction was registered. Credit: Parkour Theory, for the clips and the scenes.

**Question:** how close is the NLF skeleton, made from the video alone, to the performer in Parkour Theory's 3D scene of the same clip?

**Method:** 48 clips. One rotation per clip lines up the two cameras, one shift of at most 1 frame lines up the time, sizes are made equal. The figures below use the 32 clips where the scene and the video last the same time, within 0.1 second.

| Median over 32 clips | |
|---|---|
| Direction of the trunk | 13 degrees off |
| Full orientation of the trunk (lean and facing) | 18 degrees off |
| Clips under 30 degrees of orientation | 29 of 32 |

- **Triple Side Flip is 22 degrees off, yet the counter reads 2.5 twists on it.** The skeleton is close there, so the side-flip error comes from the counting, as noted on 12-18.
- **Bar moves are the weak spot of the pose itself.** On three flyaways and a flyaway catch, 21 to 31 % of the frames face more than 90 degrees away from the scene. One precision jump does too, on 12 % of its frames.
- **A mistake, fixed before this page was written:** the first version allowed a shift of 6 frames, which could slide bad frames off the end of a clip. A test caught it. The figures did not move.

**Limits:** the scenes are reconstructions, 45 of the 48 made by an AI agent from the same videos. This is agreement between two estimates, not an error against motion capture. One rotation per clip also charges any camera pan to the skeleton.

**Run:** `python scripts/probe_body_vs_scene.py --bench benchmarks/construct_v1 --poses FOLDER --scenes FOLDER --out FILE`
