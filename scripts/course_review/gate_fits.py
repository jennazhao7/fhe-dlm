"""Fit polynomial replacements for SiLU in every ELF-B feed-forward gate.

Calibration: one K=32 trajectory (seed 31873, every 16th position, all 33 calls;
with --with-prefix also the 12 conditioning-token positions 0-11).
Held-out: one K=32 trajectory (seed 31874). For each block and degree d this
records two fits on [-B, B], where B is 1.25 x the largest |a| seen in calibration:
  cheb  Chebyshev interpolation of SiLU (uniform approximation, no data weights)
  wls   least squares in the Chebyshev basis, weighted by b^2 (fits the gated product)
  wlsr  wls plus a uniform grid on [-B, B] carrying 1% of the weight (bounded on the domain)
plus the original fixed-form quadratic 0.5a + c a^2 from the block-1 study.
Error = ||(p(a) - SiLU(a)) * b|| / ||SiLU(a) * b|| on held-out samples, and the
same after the output projection w3.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial import chebyshev as C

from elf_trajectories import load_assets
from fhedlm import runner

DEGREES = [2, 3, 7, 15]
MARGIN = 1.25
PREFIX = 12  # 4 mode, 4 time and 4 guidance tokens precede the 1,024 content positions
WITH_PREFIX = False
CONTENT_ONLY = False  # v4: positions 12, 28, 44, ... only; the client evaluates the 12 conditioning positions


def depth(d):
    """Multiplicative levels: ceil(log2(d)) for p(a), one for x b."""
    return int(np.ceil(np.log2(d))) + 1


@torch.inference_mode()
def collect(model, cfg, width, tok, device, seed):
    store = {i: [] for i in range(len(model.blocks))}
    handles = []
    for i, blk in enumerate(model.blocks):
        def hook(m, inp, out, i=i):
            a, b = out.chunk(2, -1)
            if CONTENT_ONLY:
                idx = list(range(PREFIX, a.shape[1], 16))
            else:
                idx = sorted(set(range(0, a.shape[1], 16)) | (set(range(PREFIX)) if WITH_PREFIX else set()))
            store[i].append((a[:, idx].reshape(-1, a.shape[-1]).cpu(), b[:, idx].reshape(-1, b.shape[-1]).cpu()))
        handles.append(blk.mlp.w12.register_forward_hook(hook))
    runner.run_config(model, cfg, width, 32, 1, seed, tok, device=device, step_hook=lambda i: None)
    for h in handles:
        h.remove()
    return {i: (torch.cat([x[0] for x in v]).double(), torch.cat([x[1] for x in v]).double()) for i, v in store.items()}


def silu(x):
    return x / (1 + np.exp(-x))


def fit(a, b, d, B, kind):
    if kind == 'cheb':
        return C.chebinterpolate(lambda t: silu(t * B), d)
    sub = np.random.default_rng(0).choice(a.size, size=min(a.size, 2_000_000), replace=False)
    x, w = a.ravel()[sub], np.abs(b.ravel()[sub])
    if kind == 'wlsr':
        # Domain penalty: a uniform grid on [-B, B] carrying 1% of the data weight
        # keeps p bounded where calibration samples are sparse.
        g = np.linspace(-B, B, 4001)
        wg = np.full(g.size, np.sqrt(0.01 * np.square(w).sum() / g.size))
        x, w = np.concatenate([x, g]), np.concatenate([w, wg])
    return C.chebfit(x / B, silu(x), d, w=w)


def main(root, out, device):
    model, cfg, width, tok = load_assets(root, device)
    cal = collect(model, cfg, width, tok, device, 31873)
    hold = collect(model, cfg, width, tok, device, 31874)
    c_old = 0.15084195852491028
    rows, fits = [], {}
    for i, blk in enumerate(model.blocks):
        a, b = cal[i][0].numpy(), cal[i][1].numpy()
        ha, hb = hold[i][0].numpy(), hold[i][1].numpy()
        B = float(MARGIN * np.abs(a).max())
        W3 = blk.mlp.w3.weight.detach().cpu().double().numpy()
        ref = silu(ha) * hb
        ref3 = ref @ W3.T
        def err(p):
            dg = (p - silu(ha)) * hb
            return float(np.linalg.norm(dg) / np.linalg.norm(ref)), float(np.linalg.norm(dg @ W3.T) / np.linalg.norm(ref3))
        e = err(0.5 * ha + c_old * ha ** 2)
        rows.append(dict(block=i, kind='quad_fixed', degree=2, depth=2, B=B, gate_err=e[0], w3_err=e[1],
                         out_of_range=float((np.abs(ha) > B).mean())))
        for d in DEGREES:
            for kind in ['cheb', 'wls', 'wlsr']:
                coef = fit(a, b, d, B, kind)
                p = C.chebval(np.clip(ha / B, -np.inf, np.inf), coef)
                e = err(p)
                fits[f'{i}:{kind}:{d}'] = dict(B=B, coef=coef.tolist())
                rows.append(dict(block=i, kind=kind, degree=d, depth=depth(d), B=B, gate_err=e[0], w3_err=e[1],
                                 out_of_range=float((np.abs(ha) > B).mean()),
                                 abs_max_cal=float(np.abs(a).max()), abs_max_hold=float(np.abs(ha).max())))
        print(i, B, [(r['kind'], r['degree'], round(r['gate_err'], 4)) for r in rows if r['block'] == i], flush=True)
    out.write_text(json.dumps(dict(with_prefix=WITH_PREFIX, content_only=CONTENT_ONLY, calib_seed=31873, holdout_seed=31874, K=32, margin=MARGIN, rows=rows, fits=fits), indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('out', type=Path); p.add_argument('--device', default='mps')
    p.add_argument('--with-prefix', action='store_true', help='Also sample the 12 conditioning-token positions (v2)')
    p.add_argument('--content-only', action='store_true', help='Sample content positions only (v4, position split)')
    a = p.parse_args(); WITH_PREFIX = a.with_prefix; CONTENT_ONLY = a.content_only; main(a.root, a.out, a.device)
