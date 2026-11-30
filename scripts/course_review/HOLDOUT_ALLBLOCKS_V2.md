# All-block polynomial gate protocol, version 2

Frozen on November 29, 2026, before generating any of the following samples.

Why a second version: the first all-block run (HOLDOUT_ALLBLOCKS.md, seeds 2001–2032) sampled calibration activations at every 16th sequence position. That skipped positions 1–11, which hold the 12 learned conditioning tokens (4 mode, 4 time, 4 guidance). Their gate inputs are larger than any content position. On seed 2001 the exact model's own states put gate inputs up to 1.56 B at positions 1 and 8–11 from the first round, and the degree-15 polynomial diverges there. Version 1 is reported in full as run; it is not rescored or replaced.

Change: the calibration and fit-check samples add positions 0–11 (`gate_fits.py --with-prefix`, output `gate_fits_v2.json`). Everything else in the fit is unchanged: the `wlsr` fit, B = 1.25 times the largest calibration |a|, calibration seed 31873, fit-check seed 31874. A trajectory check on seed 31874 (`range_diagnostic_v2.json`) found 1 out-of-range gate input on exact states and 3 with the degree-15 gate in every block, all within 1.013 B.

Seeds 2101 through 2132 (new), 1,024 positions, K = 32, the same time grid and stochastic noise for every arm of a pair, exact decoder call in every arm. Same five arms as version 1: exact, p15_all, p7_all, p7_late, p2_late. Primary arm: p15_all.

Same acceptance rule: both judges' upper paired 95% bootstrap bound on the pooled perplexity ratio at most 1.10, and the lower bound on the mean GPT-2-token entropy change at least −0.10 nats; 4,000 bootstrap draws of whole seeds, random seed 291126. Report every arm with all bounds, token agreement, final-state error and out-of-range counts.

Erratum (added November 30, 2026, after the run; the protocol itself is unchanged): the range check above quoted the first out-of-range input of each trajectory. The largest values in `range_diagnostic_v2.json` are 1.004 B on exact states and 1.042 B with the degree-15 gate in every block.
