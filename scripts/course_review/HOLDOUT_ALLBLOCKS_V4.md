# All-block polynomial gate protocol, version 4 (position split)

Frozen on November 30, 2026, after scoring version 2 and before fitting or generating anything for this version. Version 3 was frozen earlier and runs unchanged.

What versions 1 and 2 showed: fitting the interval without the 12 conditioning positions (version 1) left those positions out of range and degree-15 trajectories diverged; widening the interval to cover them (version 2) kept inputs in range but lowered accuracy on content positions (degree 7 in rounds 25–32 went from a GPT-2 ratio of 1.19 to 1.39). No arm of either version passed.

Design change: the client evaluates the exact feed-forward layer (SiLU gate and output projection, public weights) for the 12 conditioning positions; the server polynomial covers the 1,024 content positions. The client already decrypts every position for normalization and attention, so this adds no exchange. It adds about 12/1,036 = 1.2% of the feed-forward work to the client and reveals nothing new to the server. Fits use content positions only (`gate_fits.py --content-only`, positions 12, 28, 44, …; output `gate_fits_v4.json`), with the same wlsr fit, B = 1.25 times the largest calibration |a|, calibration seed 31873, fit-check seed 31874.

Seeds 2301 through 2332 (new), 1,024 positions, K = 32, paired noise, exact decoder call.

| Arm | Server gate on content positions, all 12 blocks | Rounds | Exchanges per generation |
|---|---|---|---|
| exact | none | — | 1,584 |
| s15_all | degree 15 | 1–32 | 1,200 |
| s15_late | degree 15 | 25–32 | 1,488 |
| s7_late | degree 7 | 25–32 | 1,488 |

Primary arm: s15_all. Same acceptance rule as versions 1–3: both judges' upper paired 95% bootstrap bounds on the pooled perplexity ratio at most 1.10, and the lower bound on the mean GPT-2-token entropy change at least −0.10 nats; 4,000 bootstrap draws of whole seeds, random seed 291126. All arms are reported.
