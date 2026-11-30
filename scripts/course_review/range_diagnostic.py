"""Where do gate inputs leave the fitted interval? One p15_all trajectory, logged by block, round and position."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from elf_trajectories import load_assets
from allblock_generation import chebval
from fhedlm import runner

SPLIT = False  # v4: positions 0-11 use the exact gate; reported positions are then offset by 12


@torch.inference_mode()
def main(root, fits_path, out, device, seed, arm_degree, K=32):
    model, cfg, width, tok = load_assets(root, device)
    fits = json.loads(fits_path.read_text())['fits']
    exact = [blk.mlp.forward for blk in model.blocks]
    log = []
    rnd = [0]

    def make(i, blk, approx):
        f = fits[f'{i}:wlsr:{arm_degree}']
        B, coef = f['B'], [float(c) for c in f['coef']]
        def fwd(x, deterministic=True):
            a, b = blk.mlp.w12(x).chunk(2, -1)
            if SPLIT:
                a = a[:, 12:]
            r = (a.abs() / B).amax(-1)  # (batch, positions)
            hit = (r > 1).nonzero().tolist()
            log.append(dict(block=i, round=rnd[0], max_ratio=float(r.max()),
                            positions=sorted({h[1] for h in hit}), count=int((a.abs() > B).sum())))
            if not approx:
                return exact[i](x, deterministic)
            if SPLIT:
                a_full, b_full = blk.mlp.w12(x).chunk(2, -1)
                g = torch.cat([torch.nn.functional.silu(a_full[:, :12]), chebval(a_full[:, 12:] / B, coef)], 1)
                return blk.mlp.w3(g * b_full)
            return blk.mlp.w3(chebval(a / B, coef) * b)
        return fwd

    results = {}
    for name, approx in [('exact_states', False), ('p_all', True)]:
        log.clear()
        fwds = [make(i, blk, approx) for i, blk in enumerate(model.blocks)]
        def choose(i):
            rnd[0] = i
            for j, blk in enumerate(model.blocks):
                blk.mlp.forward = fwds[j] if i < K else exact[j]
        runner.run_config(model, cfg, width, K, 1, seed, tok, device=device, step_hook=choose)
        for j, blk in enumerate(model.blocks):
            blk.mlp.forward = exact[j]
        pos = Counter(p for r in log for p in r['positions'])
        first = next((r for r in log if r['count']), None)
        results[name] = dict(total_out=sum(r['count'] for r in log),
                             by_block={i: sum(r['count'] for r in log if r['block'] == i) for i in range(12)},
                             by_round={k: sum(r['count'] for r in log if r['round'] == k) for k in range(K)},
                             top_positions=pos.most_common(10), first_exceedance=first,
                             max_ratio=max(r['max_ratio'] for r in log))
        print(name, results[name]['total_out'], results[name]['top_positions'][:5], first, flush=True)
    out.write_text(json.dumps(dict(seed=seed, degree=arm_degree, results=results), indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('fits', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--device', default='mps'); p.add_argument('--seed', type=int, default=2001); p.add_argument('--degree', type=int, default=15)
    p.add_argument('--split', action='store_true')
    a = p.parse_args(); SPLIT = a.split; main(a.root, a.fits, a.out, a.device, a.seed, a.degree)
