# Late-round holdout protocol

Frozen on November 29, 2026 before generating any of the following samples. This is a follow-up prompted by the first-round and every-round experiments. The thresholds are operational choices for this follow-up.

Use 32 new seeds, 1901 through 1932, the same frozen coefficient, 1,024 positions and 32 denoising rounds. Compare exact generation with the polynomial gate at block 1 in rounds 25 through 32 only. Both arms retain the exact decoder. The first 24 rounds should have identical states. Use the same time grid and stochastic noise for each pair.

Count a schedule as passing this proxy-quality screen only when both judges have an upper paired 95% bootstrap bound of at most 1.10 for the pooled perplexity ratio, and the lower paired 95% bound for the mean GPT-2-token entropy change is at least −0.10 nats. Use 4,000 bootstrap samples of whole seeds, random seed 291126. Report all three bounds on either outcome. A failed screen leaves quality unresolved if a confidence interval crosses a limit. A pass establishes only these proxy criteria here. No claim about human preference follows. The projected exchange count saves eight visits across the 32 applications of block 1. The full encrypted generator has not been timed.
