import json,sys,numpy as np
from pathlib import Path
from summarize_decode_grid import extract,interval
samples=extract(Path(sys.argv[1]))
plain={c['top_p']:x[:,0] for c,x,f,j in samples if c['arm']=='ar_plain'}
rng=np.random.default_rng(5128);result=[]
for c,x,f,j in samples:
    if c['arm']!='ar_spec' or c['top_p'] not in plain:continue
    a=x[:,0];b=plain[c['top_p']]
    bs=rng.choice(a,(2000,len(a))).mean(1)-rng.choice(b,(2000,len(b))).mean(1)
    result.append(dict(p=c['top_p'],draft=c['draft'],ratio=float(np.exp(a.mean()-b.mean())),ci95=interval(np.exp(bs))))
print(json.dumps(result,indent=1))
