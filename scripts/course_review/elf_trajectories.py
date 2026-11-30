"""Paired ELF-B experiments. Put the official pytorch_elf src and repo src on PYTHONPATH."""
import argparse
import os
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from fhedlm import runner


def load_assets(root, device):
    runner.CKPT_GLOB = str(root / 'elf')
    current = Path.cwd()
    try:
        os.chdir(root / "upstream")
        model, cfg, width = runner.load_elf()
    finally:
        os.chdir(current)
    tok = AutoTokenizer.from_pretrained(str(root / 'tok'))
    return model.to(device).eval(), cfg, width, tok


@torch.inference_mode()
def main(root, out, device, seeds, trace=False, late_holdout=False):
    torch.set_num_threads(4)
    model, cfg, width, tok = load_assets(root, device)
    block = model.blocks[0]
    coeff = [0., 0.]
    def collect(module, inputs, out):
        x, gate = out.chunk(2, -1)
        x, gate = x[:, ::16], gate[:, ::16]
        basis = x.square()
        coeff[0] += float(((torch.nn.functional.silu(x)-.5*x)*basis*gate.square()).sum())
        coeff[1] += float((basis.square()*gate.square()).sum())
    handle=block.mlp.w12.register_forward_hook(collect)
    def run(k,seed,step=None):
        return runner.run_config(model,cfg,width,k,1,seed,tok,device=device,step_hook=step,keep_states=trace and step is not None)
    run(8,31873)
    handle.remove()
    c=coeff[0]/coeff[1]
    print('calibration',c,flush=True)
    exact=block.mlp.forward
    def approx(x,deterministic=True):
        a,b=block.mlp.w12(x).chunk(2,-1)
        return block.mlp.w3((.5*a+c*a.square())*b)
    records=[]
    for seed in seeds:
        for k in ([32] if late_holdout else [8,32]):
            ref=None
            for condition in (['exact','last8'] if late_holdout else ['exact','first','every']):
                def choose(i):
                    use=(condition=='every' and i<k) or (condition=='first' and i==0) or (condition=='last8' and k-8<=i<k)
                    block.mlp.forward=approx if use else exact
                result=run(k,seed,choose)
                z=result['traj'].z_final.detach().cpu().float()
                ids=result['ids'][0].tolist()
                if ref is None:
                    ref=z
                    ref_ids=ids
                    ref_history=result['traj'].z_states
                valid=[i for i,v in enumerate(ref_ids) if v!=tok.pad_token_id]
                rec=dict(seed=seed,K=k,condition=condition,text=result['texts'][0],ids=ids,
                    relative_final_rms=float(torch.linalg.vector_norm(z-ref)/torch.linalg.vector_norm(ref)),
                    agreement=sum(ids[i]==ref_ids[i] for i in valid)/max(1,len(valid)),reference_valid=len(valid))
                if trace:
                    history=result['traj'].z_states
                    rec['state_relative_rms']=[float((z0.float()-z1.float()).norm()/z1.float().norm()) for z0,z1 in zip(history,ref_history)]
                records.append(rec)
                print(seed,k,condition,rec['relative_final_rms'],rec['agreement'],flush=True)
                tmp=out.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(calib_seed=31873,c=c,device=device,max_length=cfg.max_length,rows=records)))
                tmp.replace(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--device',default='cpu');p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--trace',action='store_true')
    p.add_argument('--late-holdout',action='store_true',help='Use the exact gate and the last-eight-round schedule at K=32')
    a=p.parse_args();main(a.root,a.out,a.device,a.seeds,a.trace,a.late_holdout)
