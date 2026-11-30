# All-block polynomial gate protocol

Frozen on November 29, 2026, after the gate fits in `gate_fits.json` (calibration seed 31873, fit-check seed 31874) and before generating any of the following samples.

Why: the block-1 study changed one of twelve gates, so its late schedule saves only 8 of 128 block-1 exchanges. A deployed server would replace the gate in every block. The block-1 quadratic does not transfer: on the fit-check seed its gate error exceeds 100% in blocks 5, 8, 9 and 11. Every arm below therefore uses a per-block fit, `wlsr` in `gate_fits.py`: least squares in the Chebyshev basis on [-B, B], weighted by b², plus a uniform grid that carries 1% of the weight. B is 1.25 times the largest calibration |a| in that block. No clipping is applied, as in CKKS. The 1% weight was picked after comparing it with the unregularised fit on seed 31874, so seed 31874 is not used again.

Seeds 2001 through 2032, 1,024 positions, K = 32, the same time grid and stochastic noise for every arm of a pair. The decoder call stays exact in every arm.

| Arm | Gate in all 12 blocks | Rounds | Multiplicative depth of the gate |
|---|---|---|---|
| exact | SiLU | — | client |
| p15_all | degree-15 fit | 1–32 | 5 |
| p7_all | degree-7 fit | 1–32 | 4 |
| p7_late | degree-7 fit | 25–32 | 4 |
| p2_late | degree-2 fit | 25–32 | 2 |

Primary arm: p15_all. The others are secondary and reported with the same rule, without adjustment for multiplicity.

An arm passes this proxy-quality screen only when GPT-2 Large and Qwen2.5-1.5B both give an upper paired 95% bootstrap bound of at most 1.10 for the pooled perplexity ratio to exact, and the lower paired 95% bound for the mean GPT-2-token entropy change is at least −0.10 nats. Use 4,000 bootstrap draws of whole seeds, random seed 291126. Report all bounds, token agreement, final-state error and the fraction of gate inputs outside [-B, B], for every arm and either outcome. A pass establishes these proxy criteria only.
