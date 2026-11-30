"""Run the plaintext, 256-token matched-diversity grid. Results resume by setting."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM

import plain_probe as pp
import e2_order
from e5_circuit import build_model
from quality_spec256 import score
from spec_alpha import load_target


L = 256
CHECKPOINTS = {"student_orig": "ckpt/e1_bc256/stageB.pt",
               "student_late": "ckpt/late_kd_1826344/late/stageB.pt"}


def truncated(logits, p, temp=1.0):
    probs = (logits.float() / temp).softmax(-1)
    return e2_order.nucleus(probs, p)


def sample_token(probs, g):
    return torch.multinomial(probs, 1, generator=g)


@torch.no_grad()
def plain_ar(model, n, length, g, p):
    token = torch.full((n, 1), pp.BOS, device=pp.DEV)
    cache, parts = None, []
    for _ in range(length):
        out = model(token, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        token = sample_token(truncated(out.logits[:, -1], p), g)
        parts.append(token)
    return torch.cat(parts, 1), [length] * n


@torch.no_grad()
def spec_ar(target, draft, nseq, length, g, p_cut, size, trace=None):
    device = next(target.parameters()).device
    tokens = torch.full((nseq, length + size + 2), pp.BOS, device=device)
    lengths = torch.ones(nseq, dtype=torch.long, device=device)
    calls = torch.zeros_like(lengths)
    offsets = torch.arange(size, device=device)
    while (lengths <= length).any():
        active = torch.where(lengths <= length)[0]
        n = lengths[active]
        width = int(n.max())
        batch = torch.arange(len(n), device=device)
        pos = torch.arange(width, device=device).expand(len(n), -1)
        mask = pos < n[:, None]
        prefix = tokens[active, :width]
        hist = draft.transformer(prefix, attention_mask=mask, position_ids=pos, use_cache=True)
        h = hist.last_hidden_state[batch, n-1]
        ids, qs = [], []
        dm = mask
        for j in range(size):
            q = truncated(draft.lm_head(h), p_cut)
            token = sample_token(q, g)
            ids.append(token)
            qs.append(q)
            if j+1 < size:
                dm = torch.cat((dm, torch.ones_like(mask[:, :1])), 1)
                hist = draft.transformer(token, past_key_values=hist.past_key_values,
                                         attention_mask=dm, position_ids=(n+j)[:, None], use_cache=True)
                h = hist.last_hidden_state[:, 0]
        proposals = torch.cat(ids, 1)
        verify = target.transformer(torch.cat((prefix, proposals), 1),
                                    attention_mask=torch.cat((mask, torch.ones_like(proposals)), 1),
                                    position_ids=torch.cat((pos, n[:, None]+offsets), 1),
                                    use_cache=False).last_hidden_state
        hidden = torch.cat((verify[batch, n-1][:, None], verify[:, width:]), 1)
        p = truncated(target.lm_head(hidden), p_cut)
        q = torch.stack(qs, 1)
        chosen = proposals.unsqueeze(-1)
        ratio = p[:, :-1].gather(-1, chosen) / q.gather(-1, chosen)
        accepted = (torch.rand(proposals.shape, device=device, generator=g) < ratio.squeeze(-1)).long().cumprod(1).sum(1)
        if trace is not None:
            trace.extend(accepted.tolist())
        j = accepted.clamp(max=size-1)
        residual = (p[batch, j] - q[batch, j]).clamp_min(0)
        distribution = torch.where((accepted == size)[:, None], p[:, -1], residual)
        extra = sample_token(distribution, g).squeeze(1)
        tokens[active[:, None], n[:, None]+offsets] = proposals
        tokens[active, n+accepted] = extra
        lengths[active] += accepted+1
        calls[active] += 1
    return tokens[:, 1:length+1], calls.tolist()


@contextlib.contextmanager
def ancestral_policy(p, temp):
    forward = pp.forward_logits
    first = True
    def adjusted(model, ids):
        nonlocal first
        logits = forward(model, ids)
        if first:
            logits[:, 0, pp.BOS] = -torch.inf
            first = False
        return truncated(logits, p, temp).log()
    if p < 1 or temp != 1:
        pp.forward_logits = adjusted
    try:
        yield
    finally:
        pp.forward_logits = forward


@torch.no_grad()
def fixedk(model, n, steps, p, seed, temp=1.0, observer=None, legacy=False):
    # generate() reserves position 0 when bos=True. Replace the placeholder
    # with a sampled content token before its first forward pass.
    first = True
    g = torch.Generator(device=pp.DEV).manual_seed(seed)
    def forward(ids):
        nonlocal first
        if first and not legacy:
            blank = torch.full_like(ids, pp.MASK)
            logits = pp.forward_logits(model, blank)[:, 0].float()
            logits[:, pp.BOS] = -torch.inf
            ids[:, 0] = sample_token(truncated(logits, p, temp), g)[:, 0]
        first = False
        if observer is not None:
            observer(ids)
        return pp.forward_logits(model, ids)
    # Separate seed stream for random reveals after the position-zero draw.
    xs, calls = e2_order.generate(forward, n, L, L, L//steps, "random", p,
                                  seed if legacy else seed+1000000, not legacy, temp)
    return xs, [calls+int(not legacy)] * n


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["teacher", *CHECKPOINTS, "ar_plain", "ar_spec", "checkpoint"])
    ap.add_argument("--checkpoint")
    ap.add_argument("--sampler", choices=["ancestral", "fixedk"], default="fixedk")
    ap.add_argument("--passes", type=int, nargs="+", default=[32])
    ap.add_argument("--top-p", type=float, nargs="+", default=[1., .95, .9])
    ap.add_argument("--draft-size", type=int, nargs="+", default=[4])
    ap.add_argument("--temperature", type=float, default=1.)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--repro", action="store_true")
    ap.add_argument("--legacy-unpinned", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a=ap.parse_args()
    if a.arm is None and a.checkpoint:
        a.arm="checkpoint"
    if not a.arm or (a.arm=="checkpoint" and not a.checkpoint):
        ap.error("supply an arm or a checkpoint")
    if a.legacy_unpinned and not a.repro:
        ap.error("unpinned mode is for the historical diagnostic only")
    pp.PIN0=True
    ar=a.arm.startswith('ar_')
    if ar:
        model=load_target()
        if a.arm=="ar_spec":
            draft=AutoModelForCausalLM.from_pretrained("ckpt/drafts/gpt2_draft_4L").to(pp.DEV).eval()
    elif a.arm=="teacher":
        model=pp.load_model(pp.DEV)
    else:
        model,_=build_model(a.checkpoint or CHECKPOINTS[a.arm],"B",pp.DEV,exact_norm=True)
    judge=AutoModelForCausalLM.from_pretrained(pp.snapshot("openai-community/gpt2-large")).to(pp.DEV).eval()
    result=json.loads(a.out.read_text()) if a.out.exists() else {"settings":{}}
    axes = a.draft_size if a.arm=="ar_spec" else [0] if ar else a.passes
    for axis in axes:
        for p in a.top_p:
            cfg=dict(arm=a.arm, checkpoint=a.checkpoint, sampler=a.arm if ar else a.sampler,
                     steps=0 if ar else axis, draft=axis if ar else 0, top_p=p, temp=a.temperature,
                     n=a.n, seed=a.seed, batch=a.batch, repro=a.repro, legacy=a.legacy_unpinned)
            key=json.dumps(cfg, sort_keys=True)
            if key in result["settings"]:
                continue
            rows=[]; start=time.monotonic()
            print("START",cfg,flush=True)
            for i in range(0,a.n,a.batch):
                n=min(a.n-i,a.batch)
                seed=a.seed+i//a.batch
                if a.repro and a.sampler=="ancestral" and not ar:
                    seed=1100+(i//32)*100+(i%32)//8
                g=torch.Generator(device=pp.DEV).manual_seed(seed)
                if a.arm=="ar_plain":
                    xs,calls=plain_ar(model,n,L,g,p)
                elif a.arm=="ar_spec":
                    xs,calls=spec_ar(model,draft,n,L,g,p,axis)
                elif a.sampler=="ancestral":
                    with ancestral_policy(p,a.temperature):
                        xs=pp.sample(model,n,L,axis,seed)
                    calls=[axis+1]*n
                else:
                    xs,calls=fixedk(model,n,axis,p,seed,a.temperature,legacy=a.legacy_unpinned)
                assert xs.shape==(n,L) and (xs>=0).all() and (xs<pp.MASK).all()
                for s,t,c in zip(score(judge,xs),xs.tolist(),calls):
                    rows.append(dict(tokens=t,nll=s['nll'],H=s['entropy'],
                                     rep4=1-len(set(zip(t,t[1:],t[2:],t[3:])))/(L-3),
                                     eos=t.count(pp.BOS),passes=c,seed=seed))
                print("batch",len(rows),a.n,flush=True)
            result['settings'][key]=dict(config=cfg,rows=rows,job=os.getenv('JOB_ID'),
                                         seconds=time.monotonic()-start)
            atomic_json(a.out,result)
            print("DONE",cfg,math.exp(sum(r['nll'] for r in rows)/len(rows)),flush=True)


if __name__=="__main__":
    main()
