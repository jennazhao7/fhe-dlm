# 256-token decoding at matched diversity

**Case Z.** The teacher missed the quality match even at 256 calls. This model pair does not support the rounds claim.

**First matching call count (P\*).** Teacher none, original student none, late-KD student none.

**Speculative AR.** Draft 4 used 153.2 [150.3, 156.2] target calls at H\* = 4.701 [4.671, 4.731] nats.

**Headline ratio.** At 33 calls, teacher R = 8.29 [6.73, 10.19] and late-KD student R = 21.14 [16.81, 26.10]. At 256 calls the teacher reached R = 12.56 [9.89, 15.08] (MISS).

**Scope.** Plaintext generation. Validation status for all results: harness not validated against prior runs. R is the ratio of model perplexity to AR perplexity at matched entropy. Lower is better. Brackets give 95% sequence-bootstrap intervals.

## The AR operating point sets the diversity target

Of the three draft-4 settings, top_p = 0.9 gave the entropy closest to the specified 4.64-nat reference. Its judge PPL was 28.5 [25.9, 31.4]. At the same top_p, the draft-4 to plain-AR PPL ratio was 1.04 [0.91, 1.18]. The 64-sequence preflight CI also included 1. Every proposal was accepted in the identical-draft unit test.

[Figure 1](fig1_ppl_entropy.pdf). Caveat — harness not validated against prior runs. The judge belongs to the GPT-2 family. The real-text point serves as a reference. The open diamond marks the temperature-1.1 extension.

## The teacher did not beat AR on rounds at matched quality

At 256 calls the teacher reached R = 12.56 [9.89, 15.08] (MISS). The grid did not bracket R = 1.10. A crossover and its 95% CI cannot be estimated from the point curve. 0.0% of bootstrap draws bracketed a crossing.

| Teacher calls | Ratio to AR [95% CI] | Verdict | Draws with entropy support |
|---:|---|---|---:|
| 17 | 8.75 [7.44, 10.33] | MISS | 99.7% |
| 33 | 8.29 [6.73, 10.19] | MISS | 100.0% |
| 65 | 8.37 [6.93, 10.23] | MISS | 100.0% |
| 129 | 9.77 [8.02, 11.81] | MISS | 100.0% |
| 256 | 12.56 [9.89, 15.08] | MISS | 89.3% |

[Figure 2](fig2_matched_rounds.pdf). Caveat — harness not validated against prior runs. Teacher matching at 33, 65, 129 and 256 calls uses the temperature-1.1 extension. The bootstrap holds the linear interpolation rule fixed. The line connects tested budgets. A missing ratio means the available entropies missed the allowed range. Hollow markers use a measured endpoint within 0.03 nats.

## Late-state distillation left a large quality gap

At 32 denoising steps (33 calls), the original student had R = 28.98 [22.73, 36.99]. Late-state distillation gave R = 21.14 [16.81, 26.10]. It closed 9.4 [1.1, 17.4]% of the original log-PPL gap to AR. At the same call count, it closed 25.2 [3.2, 44.4]% of the gap to the MDLM teacher.

[Figure 3](fig3_gap_closure.pdf). Caveat — harness not validated against prior runs. One training run supplied each student checkpoint. The intervals measure sampling uncertainty for those checkpoints.

## Both samplers put the teacher ahead of the students at the same top_p

At 32 denoising steps and top_p = 0.9, the common harness gave the following PPLs. Each sampler used one extra call to pin the first token.

| Model | Ancestral PPL [95% CI] | Fixed-k PPL [95% CI] | H in the same order |
|---|---:|---:|---|
| Teacher | 60.5 [55.3, 66.2] | 63.8 [57.0, 71.7] | 4.404 / 4.383 |
| Original student | 367.1 [304.8, 430.1] | 397.2 [338.9, 457.5] | 4.386 / 4.492 |
| Late-KD student | 306.9 [275.4, 343.1] | 318.5 [279.9, 361.3] | 4.452 / 4.561 |

[Figure 4](fig4_sampler.pdf). Caveat — harness not validated against prior runs. The sampler settings have different measured entropies. Use the matched fixed-k estimates in Figure 2 for the claim.

## The AR draft length changes the target-call count

At the selected top_p, draft 8 had the lowest observed mean, 150.0 [146.6, 153.5] verifier calls per 256 tokens. The main decision uses the prespecified draft size of 4.

| Draft length | Verifier calls [95% CI] | Observed H [95% CI] |
|---:|---:|---:|
| 2 | 162.6 [160.4, 165.0] | 4.666 [4.589, 4.725] |
| 4 | 153.2 [150.3, 156.2] | 4.701 [4.671, 4.731] |
| 8 | 150.0 [146.6, 153.5] | 4.637 [4.575, 4.691] |
| 16 | 150.2 [147.2, 153.4] | 4.635 [4.543, 4.712] |

[Figure 2](fig2_matched_rounds.pdf). Caveat — harness not validated against prior runs. Drafts target the same truncated distribution. A verifier call omits draft work. Round counts alone do not measure encrypted latency.

Matching the observed entropy gives draft 8 149.1 [146.8, 151.2] and draft 16 148.9 [146.8, 151.1] calls. The lowest point estimate belongs to draft 16. Draft 16 minus draft 8 is -0.2 [-3.1, 2.8] calls. The interval includes zero. These data do not resolve a winner between the two draft lengths. The interpolation uses mean calls, with the same entropy tolerance and bootstrap as the quality analysis.

## Method and scope

We generated 8,576 unconditional sequences across 67 settings. Each setting used 128 sequences of 256 tokens, starting at seed 5000. GPT-2-large scored tokens 2 through 256. PPL is the exponential of the mean sequence NLL. H is mean within-sequence unigram entropy in nats. We interpolated log PPL between measured points in entropy order. For each of 2,000 bootstrap draws, we resampled sequences within each setting and repeated the interpolation at the resampled AR entropy. Intervals use the draws with support. Table entries give their fraction.

MATCH requires R ≤ 1.10 and an upper 95% limit ≤ 1.25. NEAR requires R ≤ 1.50 without a MATCH. MISS means R > 1.50. A round win requires MATCH below the draft-4 mean call count. At 256 fixed-k steps, one pin plus 255 single-token reveals uses 256 calls.

The comparison uses plaintext and a GPT-2-family judge. Each student method has one training run. We did not benchmark end-to-end wall-clock latency in plaintext or under encryption. An FHE diffusion pass and an FHE AR verification pass have different costs. The optional server estimates are [projected from the cost model, not measured](projected_cost.md).

## Gate decisions and deviations

- Both ancestral checks passed. The pinned fixed-k check missed its ±10% tolerance after a seed-policy retest. The unpinned diagnostic identified the position-zero policy as material. All reported comparisons use the same new harness.
- The earlier job scripts reserved four cards. To honor the one-card limit, each new job requested the named working card and selected its UUID by PCI bus. We used isolated source copies because the Mac and CRC copies of the ancestral sampler differed.
- The grid started as soon as preflight finished. We retained every base setting. The validation smoke test used independent seed streams 5300 and 5400. The seed-11 historical check was confined to preflight.
- G1a added only the specified entropy settings for unsupported curves. Curves within the 0.03-nat buffer use the nearest measured endpoint. We did not extend a fitted line outside its observed range.
- Case Z reused the existing draft-8 samples. It added one draft-16 point at 0.95 because that draft’s observed entropy at 0.9 fell 0.066 nats below H*. The new point permits interpolation to H*. The 256-call teacher also needed the single temperature extension to reach H*. Case Z ends without student training or seed-7000 confirmation.

## Low perplexity can accompany repetition

Two settings fell below the specified real-text PPL reference. We read five fixed-index samples from each. Draft-8 AR at top_p 0.9 had PPL 26.57 [23.85, 29.27]. Its samples included recognizable dialogue and occasional word repetition. At 256 calls and top_p 0.9, the teacher had PPL 26.28 [22.00, 31.43], entropy 3.832 [3.654, 4.005] and 17.0 [12.9, 21.2]% repeated four-grams. Two teacher samples began “a generation generation” and “comp comp comp (use comp”. The full samples included repeated command strings and number lists. The teacher's raw score at this setting cannot answer the matched-diversity question.

See Figure 1 for the real-text reference and Figure 2 for the matched comparison. Caveat — harness not validated against prior runs. Five samples per flagged setting illustrate the patterns and do not estimate their frequency.

See [all setting metrics](tables.md), the [analysis JSON](../plain/decode_grid_1832810_1832806/summary.json), [per-sequence outputs](../plain/decode_grid_1832810_1832806/raw), and the [decision log](../../DECISIONS.md).
