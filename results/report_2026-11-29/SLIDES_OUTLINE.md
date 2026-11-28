# Slide outline

256-token matched-diversity comparison. All findings carry the label **harness not validated against prior runs**.

## 1. At 256 tokens, the paper claim requires a quality match before a rounds win.

Count all DLM calls and AR target verifications. A smaller count matters only if the model reaches the quality threshold.

Visual — [Figure 2](fig2_matched_rounds.pdf).

## 2. Speculative AR sets the target diversity.

Draft 4 at top_p 0.9 gives H* = 4.701 [4.671, 4.731] and PPL = 28.5 [25.9, 31.4].

Visual — [Figure 1](fig1_ppl_entropy.pdf).

## 3. A common first-token rule changes the validation result.

Two ancestral checks passed. Fixed-k missed the historical tolerance after the pin and seed checks. Label every new result “harness not validated against prior runs.”

Visual — [Figure 4](fig4_sampler.pdf).

## 4. At 33 calls, the teacher and both students miss the quality target.

Teacher R = 8.29 [6.73, 10.19], original student R = 28.98 [22.73, 36.99], late-KD student R = 21.14 [16.81, 26.10].

Visual — [Figure 2](fig2_matched_rounds.pdf).

## 5. Late-state distillation closes part of the student gap.

At 32 denoising steps (33 calls), the original student had R = 28.98 [22.73, 36.99]. Late-state distillation gave R = 21.14 [16.81, 26.10]. It closed 9.4 [1.1, 17.4]% of the original log-PPL gap to AR. At the same call count, it closed 25.2 [3.2, 44.4]% of the gap to the MDLM teacher.

Visual — [Figure 3](fig3_gap_closure.pdf).

## 6. More teacher calls do not establish a rounds win.

At 256 calls the teacher reached R = 12.56 [9.89, 15.08] (MISS). The grid did not bracket R = 1.10. A crossover and its 95% CI cannot be estimated from the point curve. 0.0% of bootstrap draws bracketed a crossing.

Visual — [Figure 2](fig2_matched_rounds.pdf).

## 7. Draft length changes the AR comparison budget.

Draft 4 took 153.2 [150.3, 156.2] verifier calls. Draft 8 had the lowest observed mean at the shared sampling setting, 150.0 [146.6, 153.5]. At matched observed entropy, draft 16 minus draft 8 took -0.2 [-3.1, 2.8] calls.

Visual — [Figure 2](fig2_matched_rounds.pdf) and the draft-length table.

## 8. These plaintext measurements leave encrypted cost and human quality open.

Plaintext only. The GPT-2-large judge is related to the AR target. One training run per method. End-to-end wall-clock latency was not measured. A DLM pass and an AR verify pass have different FHE costs.

Visual — [Figure 1](fig1_ppl_entropy.pdf) and [Figure 2](fig2_matched_rounds.pdf).

## 9. The next quality test belongs at the teacher level.

The teacher missed the quality match even at 256 calls. This model pair does not support the rounds claim. Screen a new teacher on the same entropy and call grid before another student training run.

Visual — [Figure 2](fig2_matched_rounds.pdf).
