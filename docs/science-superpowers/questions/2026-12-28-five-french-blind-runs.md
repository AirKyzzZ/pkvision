# How good are the names on five more French runs?

**Question.** The author wants more runs of French championships, since the paper mostly uses international ones. Does the reader do as well there?

**Data.** Four French runs of 2025 and 2026 that the author has never marked, and one adult run of the 2024 French championships. The four were read once on 25 December with an older guide, and nobody outside the project saw those lists. All are read again from zero. The other six French championship videos we wanted could not be downloaded: YouTube asks for a sign-in, and we do not work around that.

**Method.** The same as for the last thirteen runs: two readers per run and a referee where they differ, with the same guide. The author lists the tricks alone and never sees our list.

**Score.** Fixed before anything is read:

- *Listed:* the trick has a partner in our list of tricks, by the script of the last batch.
- *Seen:* it is listed, or our list of small moves has a move that starts from 2.5 seconds before to 1.5 seconds after the author's mark. This is the rule the author asked for on 28 December. It was chosen after the earlier results, and here it is fixed in advance.
- *Named:* first row by script, second row after every disagreement is compared with the video and the unclear ones go to a two-name page with as many agreements.

**Prediction.** About 28 tricks. Listed 90%, seen 97%. Names right 72% in the first row and 78% in the second.

**No bar.** Five runs are few. The result is reported with the six French runs marked on 26 December, 33 of 36 tricks listed. The totals of the paper get the first row.

## Sealed before the page is opened (2026-12-28, 21:00)

Readings finished: 5 runs, 29 tricks. SHA-256:

- `alarm_d.py`: `0005345dbe09e95781f0dc5ace1fd6d03f3188ff186502b3927b2a9dded44671`
- `reads_d_raw.json`: `4a55b58efed9b057fa64638861adfe08243d5c92262e71eaf02096ec9c85a7bb`
- `manifest_d.json`: `dd2036297de4ef8b79723004bcea47f3c300f34c876640399584417abda4f6e4`
- `key_judge10.json`: `aed06d718351fcf35d283d7d7bb2649cdbfb566ef937f5bb5cc9bf3016f04d26`
- `key_batch_d.json`: `2b8c988d457e2413811b468c966c8a795752bc2685d9df0710ceaadf7f1a44bb`

The alarms are computed next, with the frozen scripts of the last batch, and sealed before the author gets the page.

**Alarms sealed (20:16), before the page is given.** `alarm_d.json`: `53f3657321488c492d552286d1b61dcd63a2099a93da5eaac130a10e3f2a813d`.

**These alarms are not usable, seen before the author marked.** They ring on 18 of 27 flips, against 14 of 66 in the last batch. We looked at the crops of twelve tricks: in at least four, the step that finds the athlete follows a spectator, and in others a fast camera move leaves the athlete outside the crop. The names are not affected, since the readers never use the body. The sealed file stays as the planned result. We will repair the tracking without opening the author's answers, and seal the new alarms before reading them.

## Repaired tracking (2026-12-29, before the author's names are read)

The author has marked all five runs. Their file is saved and only the number of tricks per run was looked at. The new tracker follows whoever moves against the background once the camera motion is taken out. Checked by eye on the crops: it follows the athlete in 26 of 29 tricks. In three (`p007`, `p009`, `p012`) it still follows spectators, and these three are left out of the repaired alarm, whatever the names say. The rule of the alarm is unchanged. This is a second alarm, next to the planned one, and not a confirmation. SHA-256:

- `track.py`: `6ea3163d8e4b857bce9406810cfabe63fcdc56e771caaf1f75dc34e055f172aa`
- `tracks_d.json`: `237191de62c180657b28e2de6d6bb3cff07369f3d5fe612a3e727b113c472a55`
- `alarm_d2.py`: `3e6fbaf96f741127218e09ecc1f28e9c323326a3e4e81f256ec322a9832e681b`
- `judge10_2026-12-29.jsonl`: `988b15f99f50e4bc935eb7fd5aa6183efa2e3407c258d21e6ae8dfab75db00af`

**Departure (09:45).** The graphics card is shared with another job and the bodies will take hours, so the author's names are read before the repaired alarms exist. The tracks, the rule, the three tricks left out and every script are already frozen, here or above, so the alarms cannot be adjusted to the names:

- `crop4.py`: `70d255edbe71f6bb3d64dd73f742f5d557cbd77d96fe029261afcc07db99b2ed`
- `run_d2.py`: `6cb4701c2920fc3f486c7a95da9e340776d2df0946784975eea14e77a2e3bceb`
- `score_d.py`: `970441402bf3b23ab49041e097bc4b06ce1670076a0db28202c109db3ef5559b`

## First row (2026-12-29)

- Tricks: the author marked 28, the list has all 28 (100%, 88 to 100; predicted 90%) and one more, the first half of a move the author wrote as one. With the six French runs of 26 December: 61 of 64.
- Names: 16 of 28 (57%, 39 to 73; predicted 72%). **Prediction missed.**
- Alarm with the old tracking: names right on 4 of 8 without an alarm and on 12 of 18 with one. It points the wrong way, as feared when it was declared not usable.

**Double check, before any corrected score.** Close-ups of the 12 mismatches: one is the same trick under a word the author had used before (raiz shuriken for raiz full), one is a clear error of the reader (a side push from a corner, which the author has defined as a pimp), ten are not clear to us. In one of the ten the flip happens entirely behind a block.

The agreements were checked too, and one is false: "cast side" against "loser side flip". The rule accepts the same row of the French or of the FIG table, and the FIG row is shared. The video shows a push of the hands from a seat, so the author is right and the reader is wrong. On the 49 earlier blind runs and the six French ones no name was counted right by that route alone (0 of 228 matching names in the audit). From now on only the French row counts.

So the count before the second look is 16 of 28 again: one lost, one gained. The ten unclear tricks and ten agreements are on a page with two names each, without saying who wrote which. Its key is sealed: `key_which3.json` `162020d4427e2d406fccb4473a946c9cf798f546344147fc31383e2da3f3cb10`. **Prediction:** the author keeps their own name on 8 of the 10 and calls one the same trick or not visible.

## Second row (2026-12-29)

Answers `which3_2026-12-29.jsonl` `9032780dad4915dafafacc6709f347853f8ec15eb7c5dec84d3dddab9dd01949`. The author kept their own name on all 20 clips, the ten unclear ones included (predicted 8 of 10). With the raiz shuriken counted and the cast side not, the names stay at **16 of 28 (57%, 39 to 73; predicted 78%). Prediction missed.**

What the 12 errors are:

- Seven are about what the hands do: three casts from a support, two pimps, one touch of the hand that the author does not count, one cast from a hang.
- Four are about the number or the kind of twist.
- One flip is hidden behind a block, so the video cannot settle it.

On the 13 runs before, contact was already the first cause with four of 12.

**Repaired alarms computed (29 December).** 29 of 29 bodies, `alarm_d2.json`: `0b90d4bb23ec8119a5ac6b62fd819f96e83e0181eb2037200d2977a3788c24ca`, noted before it is compared with the names.

## Third row (2026-12-29): the repaired alarm

Without `p007`, `p009` and `p012`, as declared. 23 flips.

- Planned rule: names right on 7 of 12 without an alarm (58%, 32 to 81) and on 7 of 11 with one (64%, 35 to 85), p = 1.0.
- With the names corrected after the double check: 7 of 12 and 6 of 11 (55%, 28 to 79), p = 1.0.

**The alarm does not separate right from wrong names on these phone recordings.** It rings on 11 of 23 flips, against 14 of 66 on the Worlds runs. Following the right person was not enough.

Seen afterwards, so not a test: four of the ten wrong names in these 23 flips also have a wrong count, and the alarm rings on all four. In the other six the count was right and the error was about the hands or the feet; it rings on one. The alarm compares counts, so it cannot see that second kind, and it also rings on six of the thirteen right names.
