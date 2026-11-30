import json,sys
from pathlib import Path
from plot_decode_grid import label,series_key

summary=json.loads(Path(sys.argv[1]).read_text());directory=Path(sys.argv[2])
rows=['# Decoding measurements','',
      'Harness not validated against prior runs. Every row below uses the common 256-token harness. H is per-sequence unigram entropy in nats. rep4 is the fraction of repeated four-grams. EOS is the mean number of end-of-text tokens per sequence. Calls include the position-zero call for diffusion and the verifier calls for speculative AR.','',
      '## Settings','','Brackets give percentile 95% sequence-bootstrap intervals. The judge scores tokens 2 through 256.','',
      '| Model | Sampler | Steps or draft | top_p | Temp. | n | PPL | H | rep4 | EOS/seq | Calls/seq |',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
def fmt(m,k,d):
    v=m[k]; lo,hi=m[k+'_ci95'];f=lambda v:format(v,f'.{d}f')
    return f'{f(v)} [{f(lo)}, {f(hi)}]' if hi>lo else f(v)
for s in sorted(summary['settings'],key=lambda r:(series_key(r),r['config']['sampler'],r['config']['steps'],r['config']['draft'],r['config']['temp'],r['config']['top_p'])):
    c=s['config'];m=s['metrics']
    vals=[label(series_key(s)),c['sampler'],str(c['steps'] or c['draft'] or '—'),f"{c['top_p']:g}",f"{c['temp']:g}",str(c['n'])]
    vals += [fmt(m,k,d) for k,d in [('PPL',1),('H',3),('rep4',3),('eos',2),('passes',1)]]
    rows.append('| '+' | '.join(vals)+' |')
rows+=['','## Entropy-matched comparisons','',
       '| Model | Sampler | Steps | Calls | H range | Matched PPL | Ratio to AR [95% CI] | Verdict | Bootstrap support |',
       '|---|---|---:|---:|---|---:|---|---|---:|']
for r in summary['matched']:
    ratio='—' if r['R'] is None else f"{r['R']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"
    h=r['H_range'];val='—' if not r.get('PPL') else f"{r['PPL']:.1f}"
    kind=r['verdict']+(' (endpoint)' if r['endpoint'] and r['R'] is not None else '')
    rows.append(f"| {label(r['arm'])} | {r['sampler']} | {r['steps']} | {r['passes']:g} | {h[0]:.3f}–{h[1]:.3f} | {val} | {ratio} | {kind} | {r['bootstrap_support']:.1%} |")
directory.mkdir(exist_ok=True,parents=True)
(directory/'tables.md').write_text('\n'.join(rows)+'\n')
