"""Check errors at three FFN boundaries on one real activation, varying zero padding only."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from elf_trajectories import load_assets

def main(root,lib,out,resume):
    sys.path.append(str(lib))
    import tenseal as ts
    from modules.layers import rotate_half
    model,cfg,width,_=load_assets(root,'cpu');block=model.blocks[0];states=[]
    def hook(m,args):
        states.append(args[0][0,12:16].clone());raise StopIteration
    h=block.register_forward_pre_hook(hook)
    noise=2*torch.randn((1,cfg.max_length,width),generator=torch.Generator().manual_seed(901))
    try:model(torch.cat((noise,torch.zeros_like(noise)),-1),torch.zeros(1),self_cond_cfg_scale=torch.full((1,),3.))
    except StopIteration:pass
    h.remove()
    rope=lambda x:x*model.feat_rope.freqs_cos[12:16]+rotate_half(x)*model.feat_rope.freqs_sin[12:16]
    x=states[0][None];res=x+block.attn(block.norm1(x),rope)
    xx=block.norm2(res)[0,0];a,b=block.mlp.w12(xx).chunk(2)
    aa=torch.nn.functional.silu(a)
    W=block.mlp.w12.weight.chunk(2,0)[1].T.contiguous().numpy();bias=block.mlp.w12.bias.chunk(2)[1].numpy()
    proj=block.mlp.w3.weight.T.contiguous().numpy();off=block.mlp.w3.bias.numpy()
    c=ts.context(ts.SCHEME_TYPE.CKKS,8192,coeff_mod_bit_sizes=[43,33,33,33,33,43],n_threads=2)
    c.global_scale=2**33;c.generate_galois_keys()
    ri=lambda x,y:float(np.linalg.norm(x-y)/np.linalg.norm(y))
    ref=(aa*b).numpy();output=ref@proj+off;rows=json.loads(out.read_text()) if resume else []
    for pad,fold in [(0,False),(256,False),(256,True)]:
        if any(o['input_pad']==pad and o.get('fold_bias',False)==fold for o in rows):
            continue
        vec=np.pad(xx.numpy(),(0,pad));mat=np.pad(W,((0,pad),(0,0)))
        if fold:
            vec[len(xx)]=1.;mat[len(xx)]=bias
        enc=ts.ckks_vector(c,vec);second=enc.mm(mat.tolist())
        if not fold:second=second+bias.tolist()
        g=ts.ckks_vector(c,aa.numpy())*second
        actual=(g.mm(proj.tolist())+off.tolist()).decrypt()
        fresh=(ts.ckks_vector(c,g.decrypt()).mm(proj.tolist())+off.tolist()).decrypt()
        rows.append(dict(input_pad=pad,fold_bias=fold,branch_error=ri(np.array(second.decrypt()),b.numpy()),
                         gate_error=ri(np.array(g.decrypt()),ref),chain_error=ri(np.array(actual),output),
                         refreshed_error=ri(np.array(fresh),output)))
        out.write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('lib',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    with torch.inference_mode():main(a.root,a.lib,a.out,a.resume)
