# Old notes against new notes on unseen runs

Written on 2026-12-29, before any reader has opened these runs. It replaces the plan on fifteen French runs, withdrawn the same evening because the author had already seen our list for them.

**Question.** Do the corrected notes and the glossary of 207 tricks give more right names than the notes of 28 December, on runs that the author marks blind?

**Data.** Two sets.

- *French:* nine runs in seven clips of public videos, from Rennes (March 2026, four), Bourges (June 2026, one) and Thouars (December 2025, four). They were left out of the score study because their official mark was not usable: several clips of one athlete, two athletes in one clip, a hidden cut, a short clip. For the names of tricks this does not matter. No list was ever made for them and the author never marked them. No other unseen French clip with a known adult is left in our videos. The two Thouars clips hold two athletes each, of whom the author named one. These four runs count only if the author says, before the scoring, that both athletes are 18 or older.
- *Montpellier:* the men's freestyle final of 31 May 2025, a public stream. Every full run of the live picture is taken at its first showing, in the order of the stream, at most ten. The list of these runs is added below before their first reading.

  Added on 29 December, before their first reading: the final has eight athletes and one run each, so all eight are taken, i1 to i8. Each is cut from 5 seconds before the run clock appears to 1 second after it leaves (seconds of the stream at which the clock is on screen: 595 to 622, 858 to 883.5, 1116.5 to 1130, 1358.5 to 1382, 1662 to 1687, 1990.5 to 2020.5, 2283 to 2308.5, 2543 to 2564). The third run stops after 12 seconds and is kept.

The videos stay out of the repository.

**Two arms, both read from scratch.** Two readers and a settling one where they differ, same model, same pictures, same instructions, and the order of the arms alternates between runs.

- *New:* guide, words and checks of today, and the glossary.
- *Old:* guide, words and checks as they were on 28 December, no glossary.

So a difference comes from the notes and the glossary together, or from chance between readings.

**Score,** by `score_h.py`, which gives the known result on the batch of 28 December. A trick is *listed* when a trick of the list lies within 1.5 seconds. A small move from 2.5 seconds before to 1.5 after counts as *seen*. A name is right when it has the same row in the French table. Names of the author outside the table are compared by hand with the arms hidden. Then every disagreement is checked on the video, and unclear ones go to a two-name page. The first row stays the official one.

**Primary comparison.** Right names, new against old, on all tricks the author marks in both sets, exact two-sided test on the tricks where the arms differ, p < 0.05. The two sets are also shown apart.

**Prediction.** About 110 tricks. Listed 95% in both arms. Right names among the listed ones: 65% new, 58% old, with 14 gains and 6 losses, so probably not significant (p about 0.12). If the new arm is not ahead, the gain seen on known runs, 46 against 41 of 64, came from notes written after those runs.

**Order.** The readings are sealed, and their hash added here, before the marks of the author are opened. The body alarm is not used.

**Hashes.**

- New: `GUIDE.md` `9d4fa7f847e120812f0ff8098b9a48a6aa11af25a425c29491497dc713fd795f`, `WORDS.md` `3a1b2fd8d40796ac61940cfb4e87bb25d31ad2fcdce96970dcb8f215116a827c`, `CHECKS.md` `77a75008254c0d30f1886f53462bda1b54f62aebfd8ec0d45aef849becd6adf8`, `GLOSSARY.md` `4686c3c0e87f77d2adef6fb31c63fdaab5fb4997fad9ca26bcac0d9b9adcec31`
- Old: `GUIDE.md` `2adddf576de93c8d5bca599259f544c7cda2e31de49629753733041cdcd8cc24`, `WORDS.md` `43fc592fead79575d17272eb7296c98fcc3438ed9da8e03e8a86ad733f2de583`, `CHECKS.md` `ccb5588e9d67a666662cf93b40320c84dda51d64573737560668fed8bfbf73e3`
- `read_h.js` `660e9358ebe6551fc9052dd30a4f715b24418bb5db763bce38f87d9de582d893`
- `score_h.py` `c6fc2dd710eceefa151fccffc1ad15f63496780bb2bdaf4168be10af37ae40a4`
- French readings of both arms, sealed on 29 December before the marks of the author were opened: `reads_h_raw.json` `7de27fec462e4cadf9424e861216fd2c82e9f48de310a44a3bd1177fc8f0260f`
