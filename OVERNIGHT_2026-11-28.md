# Unattended run, 2026-11-28: matched-diversity decoding comparison + conditional student training

You run alone for 5 to 8 hours. The user is away and cannot answer questions. Do not wait for input.
When a rule below does not cover a case, take the most conservative action, log it in DECISIONS.md, and continue.

## 0. Read first (in this order)

1. `START_HERE.md` (all of it). Sections 3, 4, 5 and 9 are binding: SSH rules, standing rules, CRC env, gotchas.
2. `results/plain/late_kd_1826344/summary.json`, `results/plain/quality_teacher256_1824251/summary.json`,
   `results/plain/e2_order.json` (MDLM rows only), `results/plain/e2_entropy.json` (`reference_text`).
3. `scripts/quality_spec256.py`, `scripts/late_state_kd.py`, `scripts/e2_order.py` (`generate`, `nucleus`),
   `scripts/plain_probe.py` (`sample`, `unigram_entropy`, `PIN0`), `scripts/spec_alpha.py`.

Record the start time as T0 in `DECISIONS.md` (new file, repo root). Every gate decision goes there:
time, gate ID, the numbers, the branch taken, one-line reason.

## 1. Why this run exists

Deliverable: a report and slides due tomorrow night. Your job is to produce the evidence and a results package.
The paper claim is: a DLM needs fewer rounds per committed token than an HE-friendly AR model **at matched quality**.

Known facts (256 tokens, judge gpt2-large, 64 sequences, T = 1, top_p = 1):

| Arm | Sampler | Passes | Gen PPL | Unigram entropy |
|---|---|---|---|---|
| Teacher MDLM | ancestral (`pp.sample`) | 32 (+1 pin0) | 229.0 | 4.66 |
| Teacher MDLM | fixed-k random, k = 8 (`e2_order`) | 32 | 150.8 | 4.79 |
| Teacher MDLM | fixed-k random, k = 8, top_p 0.9 | 32 | 56.8 | 4.58 |
| Teacher MDLM | fixed-k random, k = 1 | 256 | 84.7 | 4.54 |
| Student, original (`ckpt/e1_bc256/stageB.pt`) | ancestral | 32 | 1393.6 | 4.89 |
| Student, late-KD (`ckpt/late_kd_1826344/late/stageB.pt`) | ancestral | 32 | 1001.8 | 4.86 |
| Spec-AR (GPT-2 target, 4-layer draft, draft size 4) | — | 144.2 mean | 90.2 | 4.89 |
| Real text (wikitext-103 val) | — | — | 27.1 | 4.64 |

Three problems with the current comparison. Fix all three:
1. **Diversity is not matched.** PPL falls when entropy falls. Compare only at matched entropy.
2. **Passes are not matched.** The DLM used 32 passes; spec-AR used about 144. The claim is about passes.
3. **Two DLM samplers disagree** (229 vs 151 at 32 passes). Use one harness for every arm.

## 2. Hard rules (in addition to START_HERE §4)

- Queue `gpu@@jung_gpu` only. At most **2 jobs running at once, 1 GPU each**. Only cards `2F:00.0` and `86:00.0` work.
  Find how jobs 1824222, 1824251 and 1826344 got a working card (their job files and `fhedlm_*.o<id>` logs on CRC).
  Reuse that mechanism exactly. If you cannot find it: start each job with a CUDA-init check under
  `timeout -s KILL 90`; on a hang, exit with code 99. Resubmit a code-99 job at most twice.
- Do not touch the FHE pipeline, `fides_vm`, or `job_e5_pass.sh`. No encrypted runs tonight
  (L = 256 encryption is not built, and it needs 3 to 4 cards).
- `scripts/plain_probe.py` has uncommitted local edits. Compare md5 with CRC before you copy anything.
  Do not edit `plain_probe.py`, `e2_order.py` or `spec_alpha.py` in place. Import them from new scripts.
- New seeds only for new results: base seed 5000 for the grid, 7000 for confirmations. Never reuse 1100/1200/11.
- Do not edit a Python script while a job that uses it is queued (START_HERE §5).
- Git: commit locally at the end. Do not push.
- Time limits: no new GPU job after **T0 + 4:30**. The results package must be complete by **T0 + 5:30**.
  If a branch will not fit, drop it, and log the drop.

## 3. Metrics and the match rule (fixed before any result; do not change them)

Per setting, score each sequence with gpt2-large on tokens 2 to 256 (as `quality_spec256.score` does). Record:
- **Gen PPL** = exp(mean over sequences of per-sequence mean NLL).
- **H** = mean `pp.unigram_entropy`.
- **rep4** = mean over sequences of (1 − distinct 4-grams / total 4-grams).
- **EOS per sequence**, and **passes** per sequence (count the pin0 pass for DLM arms).

**Primary operating entropy H\***: run AR at top_p ∈ {1.0, 0.95, 0.9}. H\* = the AR entropy closest to the
real-text entropy 4.64. The other AR points are a sensitivity analysis only.

**Entropy-matched ratio R(arm, passes)**: an arm has points at several top_p values. Interpolate log PPL
linearly in H between the two points that bracket H\*. R = PPL_arm(H\*) / PPL_AR(H\*).
CI: 2000 bootstrap draws. Resample sequences within every setting, then recompute the interpolation.
If H\* is outside the arm's H range by more than 0.03 nats, R is **NO-OVERLAP** (see gate G1a).

**Verdict per (arm, passes):**
- **MATCH**: R ≤ 1.10 and CI upper ≤ 1.25.
- **NEAR**: R ≤ 1.50, not MATCH.
- **MISS**: R > 1.50.

**P\*(arm)** = the smallest pass count in the grid with MATCH. **N_AR** = mean spec-AR passes at H\* (draft size 4).
An arm **wins on rounds** if P\* < N_AR.

## 4. Step S0: preflight and harness (T0 to T0 + 0:45)

S0.1 Check the SSH master (START_HERE §3). If it is down: you cannot reach CRC. Go directly to **END-NOCRC**.

S0.2 `qstat -u jzhao7`. Note other jobs. Do not touch them.

S0.3 Write `scripts/decode_grid.py`. One entry point for every arm. Arguments: arm
(`teacher`, `student_orig`, `student_late`, `ar_plain`, `ar_spec`, or `--checkpoint PATH` for new students),
sampler (`ancestral` = `pp.sample`; `fixedk` = `e2_order.generate` with order `random`), passes, top_p list,
draft size (AR spec), n sequences, base seed, output JSON. Same pin0 treatment for every DLM arm.
Same scoring for every arm. Write per-sequence rows (tokens, nll, H, rep4, eos, passes). Write atomically, resumable per setting.

S0.4 Nucleus for spec-AR: apply the same top_p truncation to the target p and the draft q, renormalize,
then run the usual accept/residual rule. This samples exactly from the truncated target.
Unit tests (CPU or GPU, small):
- With draft = target, every proposal is accepted.
- `ar_spec` and `ar_plain` at top_p 0.9, 64 sequences each: PPL ratio CI must include 1.0.

S0.5 Reproduction check, on the **old** seeds, n = 64, top_p 1:
- teacher, ancestral, 32 steps → must land within ±10% of 229.0;
- teacher, fixedk, k = 8 → within ±10% of 150.8;
- student_late, ancestral, 32 → within ±10% of 1001.8.

**Gate G0:**
- All three pass and unit tests pass → go to S1.
- One fails → debug for at most 45 min (seed handling, pin0, scoring). Then retest.
- Still failing → log it. Continue with S1, but mark every result "harness not validated against prior runs"
  in RESULTS.md. Do not compare new numbers with old numbers anywhere.

## 5. Step S1: main grid (T0 + 0:45 to about T0 + 2:15)

n = 128 sequences per setting, base seed 5000. Split across the 2 cards. Suggested split:
- **Card A**: teacher (fixedk: passes {16, 32, 64, 128} × top_p {1.0, 0.95, 0.9}; ancestral: 32 × same top_p),
  then AR (`ar_plain` × top_p {1.0, 0.95, 0.9}; `ar_spec` draft {2, 4, 8} × same top_p).
- **Card B**: student_orig and student_late (same DLM settings as the teacher).

Timing guide: teacher fixedk 64 seqs took 20 s at k = 8 and 143 s at k = 1 (top_p 1); nucleus about doubles it.
If the grid will end after T0 + 2:30, drop passes 16 first, then top_p 0.95 for student_orig.

Then write `results/plain/decode_grid_<jobids>/summary.json`: every setting's metrics, R with CI and verdict
for every (arm, sampler, passes), P\* per arm, N_AR per AR top_p and draft size.

**Gate G1a (overlap):** if any arm is NO-OVERLAP at a pass count that matters for G1 (32, or P\* candidates),
run one extension for that arm only: top_p {0.85, 0.8} if the arm's H is above H\*, temperature {1.1} if below.
Max 30 min. If still NO-OVERLAP, report it as such. Do not extrapolate.

**Gate G1 (main decision).** Use the fixedk sampler for the decision. The ancestral numbers are a bridge to old results only.

| Case | Condition | Go to |
|---|---|---|
| **X** | student_late wins on rounds (P\* < N_AR) | BR-X |
| **Y** | teacher wins on rounds, student_late does not | BR-Y |
| **Z** | teacher does not win on rounds (P\* ≥ N_AR, or no MATCH at any pass count) | BR-Z |
| **W** | results are inconsistent (e.g. teacher worse than student at the same setting, or AR spec vs plain fails) | END-PACKAGE, describe the issue |

## 6. Branches

### BR-X: the converted student already wins (T0 + 2:15 to T0 + 3:30)
1. Confirm on fresh seeds (7000), n = 256: student_late and teacher at P\* and at the next lower grid pass count,
   AR at H\*. Both cards.
2. **Gate X1:** the verdict at P\* holds on the confirmation set → claim confirmed. It drops to NEAR → report
   "MATCH on the grid seeds, NEAR on fresh seeds"; use the confirmation numbers as the headline.
3. If time remains before T0 + 4:30: run BR-Y step Y1 only (the training-budget curve). It tells whether more
   training gives margin. Then END-PACKAGE.

### BR-Y: conversion is the bottleneck (T0 + 2:15 to T0 + 4:30)
Note: a "softmax student with the same budget" control is degenerate here. With exact LayerNorm and original GELU,
a softmax student is the teacher itself. The real question is whether the squared-attention gap is a training-budget
problem or a ceiling. Two parallel jobs:

- **Y1, budget curve (Card A).** Continue late-state KD from `ckpt/late_kd_1826344/late/stageB.pt` with the same
  recipe (`late_state_kd.py` settings, new script `late_state_kd2.py` with `--start`, `--steps`, `--save-every 512`).
  Target +1536 steps (2048 total). Estimate time from job 1826344's log first. If +1536 will not finish by T0 + 3:45,
  use +1024. Save at every 512.
- **Y2, sampler-matched states (Card B).** Same recipe, 512 steps from the original `ckpt/e1_bc256/stageB.pt`,
  but collect the last-half states from the **fixedk** sampler at the teacher's P\* (or 32 if P\* > 64).
  This compares to the existing 512-step ancestral late-KD at equal budget.

Evaluate every saved checkpoint with `decode_grid.py`: fixedk, passes {32, teacher P\*, N_AR rounded down to a
grid value}, top_p {1.0, 0.95, 0.9}, n = 128, seed 5000.
Report gap closure (log-PPL, entropy-matched at H\*) to the teacher and to AR, vs training steps.

**Gate Y3:**
- Any checkpoint wins on rounds → confirm it as in BR-X step 1 (n = 256, seed 7000). END-PACKAGE.
- No win, and closure still rises (closure at the last checkpoint − closure at 512 steps ≥ 0.10, CIs do not overlap)
  → report "budget-limited". If ≥ 1:15 remains before T0 + 4:30, continue the better of Y1/Y2 for +1024 steps and
  evaluate. Then END-PACKAGE.
- No win, and closure is flat (difference < 0.10, or CIs overlap) → report "conversion ceiling at this recipe".
  END-PACKAGE. Do not start new architectures tonight.

### BR-Z: even the teacher does not win on rounds (T0 + 2:15 to T0 + 3:30)
1. Add teacher fixedk at 256 passes × top_p {1.0, 0.95, 0.9}, n = 128, if missing. Find the teacher's
   **crossover**: the pass count where R crosses 1.10 (interpolate in log passes between grid points). Report it with CI.
2. Add `ar_spec` draft size 8 and 16 at H\* to find AR's lowest pass count (N_AR could be smaller than 144).
3. **Gate Z1:**
   - Teacher MATCH at 256 but not at N_AR → the DLM matches AR only with more rounds. Report the crossover.
     The rounds claim fails for this model pair at L = 256.
   - Teacher MISS or NEAR even at 256 → the MDLM base model is weaker than GPT-2 at matched diversity.
     Report it plainly. The claim needs a stronger DLM base model.
4. Do not train anything in BR-Z. END-PACKAGE.

## 7. END states

### END-PACKAGE (must finish by T0 + 5:30)
Create `results/report_2026-11-29/`:
- `RESULTS.md`: one section per finding. Each finding: one sentence, the numbers with 95% CIs, the figure name,
  and the caveat. Short sentences, plain words. Start with a 5-line summary: which case (X/Y/Z/W),
  P\* per arm, N_AR, the headline R. List every deviation from this plan.
- Figures (PDF + PNG, same style as `results/fig1_cost_per_token`):
  1. PPL vs entropy at 32 passes, one curve per arm (top_p points), AR curve, real-text point, H\* line.
  2. Entropy-matched PPL (at H\*) vs passes, log x-axis: teacher, student_orig, student_late (+ new checkpoints),
     with AR as a point at N_AR. This is the headline figure.
  3. Gap closure bars (original → late-KD → new checkpoints), to teacher and to AR, with CIs.
  4. Ancestral vs fixedk at 32 passes, all three DLM arms.
- `tables.md`: every setting, with n, PPL, H, rep4, EOS rate, passes.
- `SLIDES_OUTLINE.md`: 8 to 10 slides. One message per slide, as a sentence title. Name the figure per slide.
  Include one slide on limits: plaintext only; GPT-2 judge; one training run per method; wall-clock not measured;
  round counts are not cost (a DLM pass and an AR verify pass cost different amounts under FHE).
- Optional, only if ≥ 20 min remain: convert passes to projected FHE minutes per token with
  `scripts/e0_cost_model.py`. Label it "projected from the cost model, not measured".
Append a dated §13 to `HANDOFF.md` (job IDs, result paths, verdicts) and a short "2026-11-28 run" note in
`START_HERE.md` §8. Commit locally. Do not push.

### END-NOCRC
No CRC access. Build figure 4 and the PPL-vs-entropy figure from existing JSONs only. Write RESULTS.md with
"no new runs: SSH master was down at T0 + hh:mm". Stop.

## 8. If something breaks
- A job hangs (no log progress for 20 min): `qdel` your own job only. Resubmit once.
- Both cards fail: stop GPU work. END-PACKAGE with what exists.
- An out-of-memory error: halve the batch size once. Then skip the setting and log it.
- Any surprise result (a student better than the teacher, PPL < real text, EOS rate > 0.5): check 5 decoded samples
  by eye before you use the number. Quote 2 short samples in RESULTS.md if they explain the result.
