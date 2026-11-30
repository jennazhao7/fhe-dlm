"""Score fixed ELF texts in GPT-2 space and bootstrap whole paired trajectories."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def score(rows,root,device,judge_dir='judge',precision='float32'):
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(str(root/judge_dir))
    judge=AutoModelForCausalLM.from_pretrained(str(root/judge_dir),dtype=getattr(torch,precision)).to(device).eval()
    for row in rows:
        ids=tok(row['text'],add_special_tokens=False,truncation=True,max_length=1024,return_tensors='pt')['input_ids'].to(device)
        n=ids.numel()
        if n<2:raise ValueError('Generated fewer than two scorable tokens')
        logits=judge(ids,use_cache=False).logits[:,:-1]
        loss=torch.nn.functional.cross_entropy(logits[0].float(),ids[0,1:],reduction='mean')
        seq=ids[0].tolist()
        freq=np.asarray(list(Counter(seq).values()))/n
        r4=1-len(set(zip(seq,seq[1:],seq[2:],seq[3:])))/(n-3) if n>3 else 0
        yield dict(seed=row['seed'],K=row['K'],condition=row['condition'],tokens=n-1,nll=float(loss),
                   entropy=float(-(freq*np.log(freq)).sum()),rep4=r4,relative_final_rms=row['relative_final_rms'],agreement=row['agreement'])


def summarize(rows):
    groups={}
    for r in rows:groups.setdefault((r['K'],r['condition']),[]).append(r)
    rng=np.random.default_rng(291126)
    seeds=sorted({r['seed'] for r in rows})
    ix=np.vstack([np.arange(len(seeds)),rng.integers(len(seeds),size=(4000,len(seeds)))])
    public=[];draws={}
    def ci(x):return dict(point=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
    for (k,arm),rs in groups.items():
        rs.sort(key=lambda r:r['seed'])
        assert [r['seed'] for r in rs]==seeds
        col=lambda key:np.asarray([r[key] for r in rs])[ix]
        ppl=np.exp((col('tokens')*col('nll')).sum(1)/col('tokens').sum(1))
        draws[k,arm]=ppl
        public.append(dict(K=k,condition=arm,n=len(rs),ppl=ci(ppl),
                           **{key:ci(col(key).mean(1)) for key in ['relative_final_rms','agreement','entropy','rep4']}))
    for item in public:
        k,arm=item['K'],item['condition']
        item['ppl_ratio']=ci(draws[k,arm]/draws[k,'exact'])
    return public


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('generation',type=Path);p.add_argument('out',type=Path);p.add_argument('--device',default='cpu')
    p.add_argument('--additional',type=Path)
    p.add_argument('--judge-dir',default='judge');p.add_argument('--precision',choices=['float32','float16'],default='float32')
    a=p.parse_args();g=json.loads(a.generation.read_text())
    if a.additional:
        g['rows'].extend(json.loads(a.additional.read_text())['rows'])
    scored=[]
    for record in score(g['rows'],a.root,a.device,a.judge_dir,a.precision):
        scored.append(record)
        if len(scored)%32==0:print('scored',len(scored),'of',len(g['rows']),flush=True)
    s=summarize(scored)
    a.out.write_text(json.dumps(dict(judge=a.judge_dir,precision=a.precision,sequences=scored,summary=s),indent=1))
    for r in s:print(r['K'],r['condition'],'ppl',r['ppl'],'ratio',r['ppl_ratio'],flush=True)
