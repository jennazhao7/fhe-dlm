"""Check sequence counts, metrics, vocabulary and measured calls against the raw outputs."""
import collections,json,math
from pathlib import Path
from statistics import mean
from control import D
files=sorted((D/'raw').glob('*.json'))
count=0; nseq=0
for f in files:
    if f.name.startswith('g0'):continue
    for rec in json.loads(f.read_text()).get('settings',{}).values():
        cfg=rec['config']
        rows=rec['rows']
        assert len(rows)==cfg['n'] and all(math.isfinite(r['nll']) for r in rows)
        assert len(set(tuple(r['tokens']) for r in rows))==len(rows)
        for r in rows:
            t=r['tokens'];freq=collections.Counter(t)
            assert len(t)==256 and min(t)>=0 and max(t)<50257
            h=-sum((n/256)*math.log(n/256) for n in freq.values())
            assert abs(r['H']-h)<.000003
            rep=1-len(set(zip(t,t[1:],t[2:],t[3:])))/253
            assert rep==r['rep4'] and r['eos']==t.count(50256)
            if cfg['sampler']=='ancestral':assert r['passes']==1+cfg['steps']
            if cfg['sampler']=='fixedk':assert r['passes']==1+math.ceil(255/(256//cfg['steps']))
            if cfg['sampler']=='ar_plain':assert r['passes']==256
            if cfg['sampler']=='ar_spec':assert math.ceil(256/(1+cfg['draft']))<=r['passes']<=256
        count+=1;nseq+=len(rows)
print(f'Checked {count} complete settings and {nseq} sequences.')
