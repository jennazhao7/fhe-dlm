# Reproduce the ELF-B class report

The checkpoint is the public OpenWebText ELF-B PyTorch EMA release. Use a writable asset directory, referenced as ASSETS below. Clone the authors’ pytorch_elf branch to ASSETS/upstream and check out b29d8833609e9ab7f67cd9da39435ac5cea04837.

Run the following setup from the extracted archive root, with ASSETS set to your chosen absolute directory. The helper pins each public release and checks the ELF checkpoint hash.
```sh
git clone --branch pytorch_elf https://github.com/lillian039/ELF.git "$ASSETS/upstream"
git -C "$ASSETS/upstream" checkout b29d8833609e9ab7f67cd9da39435ac5cea04837
python scripts/course_review/download_assets.py "$ASSETS"
```
The download includes only the following files. The ELF checkpoint and config total 837 MB. GPT-2 Large needs about 3.1 GB, plus the tokenizer files.

| Repository | Local directory | Files |
|---|---|---|
| embedded-language-flows/ELF-B-owt-torch | ASSETS/elf | checkpoint_95085, config.yml |
| google-t5/t5-small | ASSETS/tok | tokenizer.json, tokenizer_config.json, config.json |
| openai-community/gpt2-large | ASSETS/judge | model.safetensors, config.json, merges.txt, tokenizer.json, vocab.json |

The ELF checkpoint SHA-256 is 52c21bfb7f920e785e0e780645c411c94e4541af4cee8f85b6f555f826d4c283. The independent base judge Qwen/Qwen2.5-1.5B needs about 3.09 GB plus tokenizer files. Place model.safetensors, config.json, tokenizer.json, tokenizer_config.json, merges.txt and vocab.json in ASSETS/qwen.

The reference environment used Python 3.12 with torch 2.14.0, transformers 5.17.0, numpy 2.5.3, matplotlib 3.11.2, einops 0.8.2, PyYAML 6.0.3, huggingface_hub 1.32.0, tokenizers 0.23.2, safetensors 0.8.0 and TenSEAL 0.3.18. These versions cover inference and evaluation. The upstream training environment has different dependency pins. The standalone CKKS benchmark uses four SEAL worker threads. The full trajectory experiments used Metal on an Apple M5 with 24 GB of unified memory.

From the repository root run the commands below with ASSETS set to an absolute path. Use a fresh OUTPUT directory. HE_LIB points to the location of the TenSEAL Python package and its compiled bindings, usually the environment site-packages directory.

```sh
export PYTHONPATH="src:$ASSETS/upstream/src"
mkdir -p "$OUTPUT"
python scripts/course_review/elf_trajectories.py "$ASSETS" "$OUTPUT/elf_trajectories.json" --device mps --seeds $(seq 811 826)
python scripts/course_review/elf_trajectories.py "$ASSETS" "$OUTPUT/elf_trajectories_extra.json" --device mps --trace --seeds $(seq 827 874)
python scripts/course_review/score_elf.py "$ASSETS" "$OUTPUT/elf_trajectories.json" "$OUTPUT/elf_quality.json" --additional "$OUTPUT/elf_trajectories_extra.json" --device mps
python scripts/course_review/score_elf.py "$ASSETS" "$OUTPUT/elf_trajectories.json" "$OUTPUT/elf_quality_qwen.json" --additional "$OUTPUT/elf_trajectories_extra.json" --device mps --judge-dir qwen --precision float16
python scripts/course_review/check_replay.py "$ASSETS" "$OUTPUT" --device mps
python scripts/course_review/diagnose_packing.py "$ASSETS" "$HE_LIB" "$OUTPUT/packing_check.json"
python scripts/course_review/elf_encrypted_block.py "$ASSETS" "$OUTPUT/elf_ckks_ipc.json" --lib "$HE_LIB" --tokens 4 --seeds 901 902 903 --calibration "$OUTPUT/elf_trajectories.json"
PYTHONPATH="$HE_LIB:$PYTHONPATH" python scripts/course_review/check_levels.py "$OUTPUT/ckks_levels.json"
python scripts/course_review/aggregate.py "$OUTPUT"
python scripts/course_review/plot_trajectory.py "$OUTPUT"
```

The scored rows contain one NLL per sequence and the number of scored token transitions. Use these counts when pooling NLL. Statistics resample whole paired seeds. Time and byte measurements omit model loading and evaluation-key setup. The three four-token inputs use actual embedding activations at initialization. The encrypted block restricts attention to that four-position window. All full-length ELF generations are plaintext.

The default implementation folds each up-projection bias into a public constant input coordinate and pads the input to 1,024 slots. The optional separate-bias flag reproduces the initial diagnostic. The primitive and packing controls use full encryption and the trained projection where specified. The cached branch is mathematically exact in plaintext.

The first 16 generation seeds were a pilot. The next 48 use the same intervention and also store the relative state error at each round. Exact replay checks cover one seed at both budgets. The Qwen sensitivity check uses the same generated texts and its own first 1,024 tokens. Do not compare absolute perplexity between tokenizers.

For the independent late-round test, apply the rule in HOLDOUT.md. These commands reproduce its 64 additional texts and the three acceptance bounds.

```sh
python scripts/course_review/elf_trajectories.py "$ASSETS" "$OUTPUT/elf_late.json" --device mps --late-holdout --seeds $(seq 1901 1932)
python scripts/course_review/score_elf.py "$ASSETS" "$OUTPUT/elf_late.json" "$OUTPUT/elf_late_gpt.json" --device mps
python scripts/course_review/score_elf.py "$ASSETS" "$OUTPUT/elf_late.json" "$OUTPUT/elf_late_qwen.json" --device mps --judge-dir qwen --precision float16
python scripts/course_review/holdout_decision.py "$OUTPUT"
```

## All-block polynomial gates, degree-15 encrypted block, report and slides

These commands reproduce Sections 4.2 (Table 3), 4.6 and 4.7 of the report. `HOLDOUT_ALLBLOCKS.md` and `HOLDOUT_ALLBLOCKS_V2.md` to `_V4.md` give the frozen rules. Version 1 calibrates on every 16th position; version 2 adds the 12 conditioning positions; version 3 reuses the version-2 fits for late degree-15 schedules; version 4 fits content positions only and lets the client evaluate the 12 conditioning positions exactly.

```sh
export PYTHONPATH="src:scripts/course_review:$ASSETS/upstream/src"
python scripts/course_review/gate_fits.py "$ASSETS" "$OUTPUT/gate_fits.json"
python scripts/course_review/gate_fits.py "$ASSETS" "$OUTPUT/gate_fits_v2.json" --with-prefix
python scripts/course_review/range_diagnostic.py "$ASSETS" "$OUTPUT/gate_fits.json" "$OUTPUT/range_diagnostic.json" --seed 2001
python scripts/course_review/range_diagnostic.py "$ASSETS" "$OUTPUT/gate_fits_v2.json" "$OUTPUT/range_diagnostic_v2.json" --seed 31874
python scripts/course_review/allblock_generation.py "$ASSETS" "$OUTPUT/gate_fits.json" "$OUTPUT/elf_allblocks.json" --seeds $(seq 2001 2032)
python scripts/course_review/allblock_generation.py "$ASSETS" "$OUTPUT/gate_fits_v2.json" "$OUTPUT/elf_allblocks_v2.json" --seeds $(seq 2101 2132)
for v in "" _v2; do
  python scripts/course_review/score_elf.py "$ASSETS" "$OUTPUT/elf_allblocks$v.json" "$OUTPUT/elf_allblocks${v}_gpt.json" --device mps
  python scripts/course_review/score_elf.py "$ASSETS" "$OUTPUT/elf_allblocks$v.json" "$OUTPUT/elf_allblocks${v}_qwen.json" --device mps --judge-dir qwen --precision float16
done
python scripts/course_review/allblock_generation.py "$ASSETS" "$OUTPUT/gate_fits_v2.json" "$OUTPUT/elf_allblocks_v3.json" --seeds $(seq 2201 2232) --arms exact p15_late p15_last16
python scripts/course_review/gate_fits.py "$ASSETS" "$OUTPUT/gate_fits_v4.json" --content-only
python scripts/course_review/range_diagnostic.py "$ASSETS" "$OUTPUT/gate_fits_v4.json" "$OUTPUT/range_diagnostic_v4.json" --seed 31874 --split
python scripts/course_review/allblock_generation.py "$ASSETS" "$OUTPUT/gate_fits_v4.json" "$OUTPUT/elf_allblocks_v4.json" --seeds $(seq 2301 2332) --arms exact s15_all s15_late s7_late
for v in _v3 _v4; do
  python scripts/course_review/score_elf.py "$ASSETS" "$OUTPUT/elf_allblocks$v.json" "$OUTPUT/elf_allblocks${v}_gpt.json" --device mps
  python scripts/course_review/score_elf.py "$ASSETS" "$OUTPUT/elf_allblocks$v.json" "$OUTPUT/elf_allblocks${v}_qwen.json" --device mps --judge-dir qwen --precision float16
done
python scripts/course_review/allblock_decision.py "$OUTPUT"
python scripts/course_review/plot_gate_fits.py "$OUTPUT"
python scripts/course_review/plot_protocol.py "$OUTPUT"
python scripts/course_review/elf_encrypted_block.py "$ASSETS" "$OUTPUT/elf_ckks_poly15.json" --lib "$HE_LIB" --tokens 4 --seeds 901 902 903 \
  --calibration "$OUTPUT/elf_trajectories.json" --ring 16384 --moduli 50 38 38 38 38 38 38 38 38 50 --scale-bits 38 \
  --arms exact cached poly --fits "$OUTPUT/gate_fits_v2.json" --degree 15
python scripts/course_review/build_report.py                       # needs python-docx
NODE_PATH=<dir containing pptxgenjs> node scripts/course_review/build_slides.js
python scripts/course_review/package.py
```

The degree-15 benchmark ran with no other job on the machine. A separate check found that seven 38-bit levels suffice for the degree-15 server path and six fail; the benchmark keeps one spare level.
