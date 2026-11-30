"""Short-sequence hybrid execution of the trained first ELF-B block, with real CKKS messages."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
import numpy as np
from elf_trajectories import load_assets


def server_process(pipe,root,lib,keybytes,c,fold_bias,poly=None):
    sys.path.append(str(lib))
    import tenseal as ts
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    model,_,_,_=load_assets(root,'cpu')
    block=model.blocks[0]
    public=ts.context_from(keybytes,n_threads=4)
    assert not public.has_secret_key()
    # Convert public parameters once, outside timed requests.
    def params(w,b,scale=1.):
        return (ts.plain_tensor((w.T.contiguous()*scale).numpy()),(b*scale).tolist())
    def wp(layer):return params(layer.weight,layer.bias)
    weights={}
    for name,layer in [('qkv',block.attn.qkv),('o',block.attn.proj),('down',block.mlp.w3)]:
        weights[name]=wp(layer)
    w1,w2=block.mlp.w12.weight.chunk(2,0)
    b1,b2=block.mlp.w12.bias.chunk(2)
    folds=[('a',w1,b1,1.),('b',w2,b2,1.),('ac',w1,b1,c),('bc',w2,b2,1/c)]
    if poly:folds.append(('at',w1,b1,1/poly['B']))
    for name,w,b,scale in folds:
        if fold_bias:
            # 768 inputs plus a public one and 255 zeros. A diagonal product
            # now repeats the entire affine result throughout the 4096 slots.
            packed=torch.cat((w,b[:,None],torch.zeros((w.shape[0],255))),dim=1)
            weights[name]=(ts.plain_tensor((packed.T.contiguous()*scale).numpy()),None)
        else:
            weights[name]=params(w,b,scale)
    def lin(v,key):
        w,b=weights[key]
        out=v.mm(w)
        return out if b is None else out+b
    saved=[]
    def server(q,stage):
        vec=[ts.ckks_vector_from(public,msg) for msg in q]
        if stage=='up':
            result=[lin(v,key) for v in vec for key in ('a','b')]
        elif stage=='gate_input':
            saved[:] = [lin(v,'b') for v in vec]
            result=[lin(v,'a') for v in vec]
        elif stage=='gate_output':
            assert len(vec)==len(saved)
            result=[lin(v*b,'down') for v,b in zip(vec,saved)]
            saved.clear()
        elif stage=='fused':
            result=[]
            for v in vec:
                a,b=lin(v,'ac'),lin(v,'bc')
                result.append(lin((a*b)*(a+.5),'down'))
        elif stage=='poly':
            # p(a) = sum_k coef_k T_k(a/B), evaluated by TenSEAL polyval in the power basis of a/B;
            # 1/B is folded into the public projection.
            from numpy.polynomial import chebyshev as C
            power=C.cheb2poly(poly['coef']).tolist();result=[]
            for v in vec:
                t,b=lin(v,'at'),lin(v,'b')
                result.append(lin(t.polyval(power)*b,'down'))
        else:result=[lin(v,stage) for v in vec]
        return [v.serialize() for v in result]
    pipe.send('public-only worker ready')
    while True:
        request=pipe.recv()
        if request is None:break
        stage,msgs=request
        t=perf_counter()
        response=server(msgs,stage)
        pipe.send((response,perf_counter()-t))
    pipe.close()


def main(root,out,lib,n_tokens,seeds,c,fold_bias,ring=8192,moduli=(43,33,33,33,33,43),scale_bits=33,arms=('exact','cached','quadratic'),poly=None):
    # Keep the existing NumPy and Torch environment; import only the HE bindings from lib.
    sys.path.append(str(lib))
    import tenseal as ts
    from modules.layers import rotate_half
    arms_all=arms
    torch.set_num_threads(2)
    model, cfg, width, tok=load_assets(root,'cpu')
    block=model.blocks[0]
    client=ts.context(ts.SCHEME_TYPE.CKKS,ring,coeff_mod_bit_sizes=list(moduli),n_threads=4)
    client.global_scale=2**scale_bits
    client.generate_galois_keys()
    keybytes=client.serialize(save_secret_key=False,save_galois_keys=True,save_relin_keys=True)
    import multiprocessing as mp
    ctx=mp.get_context('spawn')
    pipe,peer=ctx.Pipe()
    worker=ctx.Process(target=server_process,args=(peer,root,lib,keybytes,c,fold_bias,poly))
    worker.start()
    peer.close()
    assert pipe.recv()=='public-only worker ready'
    captures=[]
    def capture(module,args):
        captures.append(args[0][0,12:12+n_tokens].detach().clone())
        raise StopIteration
    h=block.register_forward_pre_hook(capture)
    for seed in seeds:
        z=2*torch.randn((1,cfg.max_length,width),generator=torch.Generator().manual_seed(seed))
        try:model(torch.cat([z,torch.zeros_like(z)],-1),torch.zeros(1),self_cond_cfg_scale=torch.full((1,),3.))
        except StopIteration:pass
    h.remove()
    cos=model.feat_rope.freqs_cos[12:12+n_tokens]
    sin=model.feat_rope.freqs_sin[12:12+n_tokens]
    def rope(x):return x*cos+rotate_half(x)*sin
    records=[]
    for idx,(seed,x) in enumerate(zip(seeds,captures)):
        exact=block(x[None],rope_fn=rope)[0]
        arms=list(arms_all)
        for arm in arms[idx%len(arms):]+arms[:idx%len(arms)]:
            rows=[]
            def exchange(t,stage):
                t0=perf_counter()
                if fold_bias and stage in ('up','gate_input','fused','poly'):
                    t=torch.cat((t,torch.ones((len(t),1)),torch.zeros((len(t),255))),dim=1)
                msgs=[ts.ckks_vector(client,row.tolist()).serialize() for row in t]
                t1=perf_counter()
                pipe.send((stage,msgs))
                resp,server_s=pipe.recv()
                t2=perf_counter()
                val=torch.tensor([ts.ckks_vector_from(client,v).decrypt() for v in resp],dtype=torch.float32)
                rows.append(dict(stage=stage,up=sum(map(len,msgs)),down=sum(map(len,resp)),
                                 server_s=server_s,ipc_s=t2-t1-server_s,client_codec_s=t1-t0+perf_counter()-t2))
                return val
            start=perf_counter()
            def evaluate(apply):
                flat=apply(block.norm1(x),'qkv')
                q,k,v=flat.reshape(n_tokens,3,12,64).permute(1,2,0,3)
                att=torch.nn.functional.scaled_dot_product_attention(rope(block.attn.q_norm(q)),rope(block.attn.k_norm(k)),v)
                residual=x+apply(att.transpose(0,1).reshape(n_tokens,768),'o')
                norm=block.norm2(residual)
                if arm=='exact':
                    ab=apply(norm,'up').reshape(n_tokens,2,-1)
                    delta=apply(torch.nn.functional.silu(ab[:,0])*ab[:,1],'down')
                elif arm=='cached':
                    a=apply(norm,'gate_input')
                    delta=apply(torch.nn.functional.silu(a),'gate_output')
                elif arm=='poly':delta=apply(norm,'poly')
                else:delta=apply(norm,'fused')
                return residual+delta
            got=evaluate(exchange)
            elapsed=perf_counter()-start
            pending=[]
            def plain(t,stage):
                if stage=='qkv':return block.attn.qkv(t)
                if stage=='o':return block.attn.proj(t)
                if stage=='down':return block.mlp.w3(t)
                if stage=='gate_output':return block.mlp.w3(t*pending.pop())
                a,b=block.mlp.w12(t).chunk(2,-1)
                if stage=='gate_input':
                    pending.append(b)
                    return a
                if stage=='fused':return block.mlp.w3((.5*a+c*a.square())*b)
                if stage=='poly':
                    from allblock_generation import chebval
                    return block.mlp.w3(chebval(a/poly['B'],poly['coef'])*b)
                return torch.stack((a,b),1).reshape(2*n_tokens,-1)
            ref=evaluate(plain)
            rms=lambda a,b:float((a-b).norm()/b.norm())
            rec=dict(seed=seed,arm=arm,tokens=n_tokens,stages=rows,total_s=elapsed,
                     client_s=elapsed-sum(r['server_s']+r['ipc_s'] for r in rows),
                     ckks_relative_error=rms(got,ref),total_relative_error=rms(got,exact),
                     plain_relative_error=rms(ref,exact))
            print(seed,arm,round(elapsed,2),rec['ckks_relative_error'],flush=True)
            records.append(rec)
            out.write_text(json.dumps(dict(seeds=seeds,public_has_secret_key=False,transport="local multiprocessing pipe",
                public_context_bytes=len(keybytes),fold_bias=fold_bias,degree=ring,coeff_modulus_bits=list(moduli),
                scale_bits=scale_bits,threads=4,c=c,poly=poly,records=records),indent=1))

    pipe.send(None)
    worker.join()
    assert worker.exitcode==0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--lib',type=Path,required=True)
    p.add_argument('--tokens',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--separate-bias',action='store_true',help='Reproduce the initial logical-slot bias diagnostic')
    p.add_argument('--ring',type=int,default=8192);p.add_argument('--moduli',type=int,nargs='+',default=[43,33,33,33,33,43])
    p.add_argument('--scale-bits',type=int,default=33);p.add_argument('--arms',nargs='+',default=['exact','cached','quadratic'])
    p.add_argument('--fits',type=Path,help='gate_fits.json; enables the poly arm with the block-1 wlsr fit');p.add_argument('--degree',type=int,default=15)
    a=p.parse_args()
    poly=None
    if a.fits:
        f=json.loads(a.fits.read_text())['fits'][f'0:wlsr:{a.degree}'];poly=dict(B=f['B'],coef=f['coef'],degree=a.degree)
    with torch.inference_mode():main(a.root,a.out,a.lib,a.tokens,a.seeds,json.loads(a.calibration.read_text())['c'],not a.separate_bias,
        a.ring,a.moduli,a.scale_bits,a.arms,poly)
