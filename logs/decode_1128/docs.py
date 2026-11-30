from pathlib import Path
from z_package import ROOT,D,s,p,get,ratio,zline,crossing,decision,best,gap,pct,fmt
jobs=[line.split('\t') for line in (D/'jobs.tsv').read_text().splitlines()]
zjobs=', '.join(j[2] for j in jobs if j[3].startswith('z'))
h=ROOT/'HANDOFF.md'
tag='## 13. Matched-diversity plaintext decoding at 256 tokens (2026-11-28)'
assert tag not in h.read_text()
with h.open('a') as f:
    f.write(f"""
{tag}

**Case Z.** {decision} At 33 calls, the teacher's entropy-matched PPL ratio to speculative AR was {ratio(get('teacher',32))}. The late-KD student's ratio was {ratio(get('student_late',32))}. Late-state distillation closed {pct(gap('teacher'))} of the original log-PPL gap to the teacher and {pct(gap('ar_spec'))} of the gap to AR. Brackets give 95% bootstrap intervals.

{zline} {crossing} Draft-4 AR used {fmt(p['N_AR'],p['N_AR_ci95'],1)} verifier calls at the primary entropy of {p['H']:.3f} nats. Case Z ended without additional training. Screen a stronger plaintext teacher at the same diversity before another student conversion.

The harness did not pass the historical fixed-k reproduction check with the required first-token pin. Compare models within this run. G0 jobs were 1832781, 1832782 and 1832790. The base-grid jobs were 1832810 and 1832806. The overlap jobs were 1833149 and 1833150. Case Z jobs were {zjobs}. All GPU jobs ran on the two named working cards in the Jung queue.

Use [the results and caveats](results/report_2026-11-29/RESULTS.md), [tables](results/report_2026-11-29/tables.md), [slide outline](results/report_2026-11-29/SLIDES_OUTLINE.md), [sequence data and analysis](results/plain/decode_grid_1832810_1832806/) and [gate log](DECISIONS.md). Run `scripts/decode_grid.py` on a GPU for generation. Run `python scripts/summarize_decode_grid.py results/plain/decode_grid_1832810_1832806/raw summary.json` to reproduce the matched analysis.
""")
start=ROOT/'START_HERE.md'
key='## 8. What stands between us and a working FHE-DLM model (priority order)\n'
txt=start.read_text()
assert key in txt and '**2026-11-28 run.**' not in txt
note=f"\n**2026-11-28 run.** At 256 tokens in plaintext, the MDLM teacher and both students missed the matched-diversity quality threshold at every tested budget below AR's {p['N_AR']:.1f} calls. Case Z tested the teacher through 256 calls. Screen a stronger teacher first. See [results](results/report_2026-11-29/RESULTS.md) and [HANDOFF §13](HANDOFF.md#13-matched-diversity-plaintext-decoding-at-256-tokens-2026-11-28) for the ratios and the historical-validation caveat.\n"
start.write_text(txt.replace(key,key+note))
