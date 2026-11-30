"""Recompute two unchanged trajectories to check the common-noise negative control."""
import argparse,json
from pathlib import Path
import torch
from elf_trajectories import load_assets
from fhedlm import runner

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('directory',type=Path)
    p.add_argument('--device',default='mps');a=p.parse_args()
    torch.set_num_threads(4)
    data=json.loads((a.directory/'elf_trajectories.json').read_text());rows=[]
    with torch.inference_mode():
        model,cfg,width,tok=load_assets(a.root,a.device)
        for k in (8,32):
            old=next(r for r in data['rows'] if r['seed']==811 and r['K']==k and r['condition']=='exact')
            new=runner.run_config(model,cfg,width,k,1,811,tok,device=a.device)
            ids=new['ids'][0].tolist();agree=sum(i==j for i,j in zip(ids,old['ids']))
            rows.append(dict(seed=811,K=k,positions=len(ids),matches=agree))
    (a.directory/'replay.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
