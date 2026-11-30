# All-block polynomial gate protocol, version 3 (late degree-15 schedules)

Frozen on November 30, 2026, while the version-2 generations were running and before any version-2 text was scored by a judge. Version-2 token agreement and state errors had been printed; judge scores had not.

Purpose: locate the latest-starting schedule that a degree-15 server gate in all 12 blocks tolerates. Version 2 tests degree 15 in every round; this run tests it in the last 8 and the last 16 of 32 rounds. The result is reported whatever version 2 shows.

Fits: `gate_fits_v2.json` (wlsr, degree 15, calibration with the 12 conditioning positions), unchanged. Seeds 2201 through 2232 (new), 1,024 positions, K = 32, paired noise, exact decoder call.

| Arm | Gate in all 12 blocks | Rounds | Exchanges per generation |
|---|---|---|---|
| exact | SiLU at the client | — | 1,584 |
| p15_late | degree-15 fit | 25–32 | 1,488 |
| p15_last16 | degree-15 fit | 17–32 | 1,392 |

Same acceptance rule as versions 1 and 2: both judges' upper paired 95% bootstrap bounds on the pooled perplexity ratio at most 1.10, and the lower bound on the mean GPT-2-token entropy change at least −0.10 nats; 4,000 bootstrap draws of whole seeds, random seed 291126.
