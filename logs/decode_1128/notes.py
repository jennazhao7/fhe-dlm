import json
from pathlib import Path
from control import D
s=json.loads((D/'terminal.json').read_text())
def row(arm,steps,draft):
    return next(r['metrics'] for r in s['settings'] if r['config']['arm']==arm and r['config']['steps']==steps and r['config']['draft']==draft and r['config']['top_p']==.9 and r['config']['temp']==1)
def val(m,key,d=2,factor=1):
    x=m[key]*factor;l,h=[factor*v for v in m[key+'_ci95']]
    return f'{x:.{d}f} [{l:.{d}f}, {h:.{d}f}]'
a=row('ar_spec',0,8);t=row('teacher',256,0)
(D/'terminal_notes.md').write_text(f"""
## Low perplexity can accompany repetition

Two settings fell below the specified real-text PPL reference. We read five fixed-index samples from each. Draft-8 AR at top_p 0.9 had PPL {val(a,'PPL')}. Its samples included recognizable dialogue and occasional word repetition. At 256 calls and top_p 0.9, the teacher had PPL {val(t,'PPL')}, entropy {val(t,'H',3)} and {val(t,'rep4',1,100)}% repeated four-grams. Two teacher samples began “a generation generation” and “comp comp comp (use comp”. The full samples included repeated command strings and number lists. The teacher's raw score at this setting cannot answer the matched-diversity question.

See Figure 1 for the real-text reference and Figure 2 for the matched comparison. Caveat — harness not validated against prior runs. Five samples per flagged setting illustrate the patterns and do not estimate their frequency.
""")
