"""Paired generations with a per-block polynomial gate in all 12 ELF-B blocks (HOLDOUT_ALLBLOCKS.md)."""
import argparse
import json
from pathlib import Path

import torch

from elf_trajectories import load_assets
from fhedlm import runner

ARMS = {  # name: (fit kind, degree, rounds as a predicate on (i, K))
    'exact': None,
    'p15_all': ('wlsr', 15, lambda i, k: i < k),
    'p7_all': ('wlsr', 7, lambda i, k: i < k),
    'p7_late': ('wlsr', 7, lambda i, k: k - 8 <= i < k),
    'p2_late': ('wlsr', 2, lambda i, k: k - 8 <= i < k),
    'p15_late': ('wlsr', 15, lambda i, k: k - 8 <= i < k),
    'p15_last16': ('wlsr', 15, lambda i, k: k - 16 <= i < k),
    # v4 position split: the client evaluates the exact feed-forward on the 12 conditioning positions
    's15_all': ('wlsr', 15, lambda i, k: i < k, 'split'),
    's15_late': ('wlsr', 15, lambda i, k: k - 8 <= i < k, 'split'),
    's7_late': ('wlsr', 7, lambda i, k: k - 8 <= i < k, 'split'),
}
PREFIX = 12
DEFAULT_ARMS = ['exact', 'p15_all', 'p7_all', 'p7_late', 'p2_late']


def chebval(t, coef):
    """Clenshaw recurrence; t is not clipped, so |t| > 1 diverges as it would under CKKS."""
    b1 = torch.zeros_like(t); b2 = torch.zeros_like(t)
    for c in reversed(coef[1:]):
        b1, b2 = 2 * t * b1 - b2 + c, b1
    return t * b1 - b2 + coef[0]


@torch.inference_mode()
def main(root, fits_path, out, device, seeds, K=32, arms=None):
    arms = arms or DEFAULT_ARMS
    torch.set_num_threads(4)
    model, cfg, width, tok = load_assets(root, device)
    fits = json.loads(fits_path.read_text())['fits']
    exact = [blk.mlp.forward for blk in model.blocks]
    stats = {'n': 0, 'out': 0}

    def make(i, blk, kind, d, split=False):
        f = fits[f'{i}:{kind}:{d}']
        B, coef = f['B'], [float(c) for c in f['coef']]
        def fwd(x, deterministic=True):
            a, b = blk.mlp.w12(x).chunk(2, -1)
            if split:
                g = torch.cat([torch.nn.functional.silu(a[:, :PREFIX]), chebval(a[:, PREFIX:] / B, coef)], 1)
                a_srv = a[:, PREFIX:]
            else:
                g, a_srv = chebval(a / B, coef), a
            stats['n'] += a_srv.numel(); stats['out'] += int((a_srv.abs() > B).sum())
            return blk.mlp.w3(g * b)
        return fwd

    approx = {arm: [make(i, blk, ARMS[arm][0], ARMS[arm][1], len(ARMS[arm]) > 3) for i, blk in enumerate(model.blocks)]
              for arm in arms if ARMS[arm]}
    records = []
    for seed in seeds:
        ref = None
        for arm in arms:
            spec = ARMS[arm]
            stats['n'] = stats['out'] = 0
            def choose(i):
                use = spec is not None and spec[2](i, K)
                for j, blk in enumerate(model.blocks):
                    blk.mlp.forward = approx[arm][j] if use else exact[j]
            result = runner.run_config(model, cfg, width, K, 1, seed, tok, device=device, step_hook=choose)
            for j, blk in enumerate(model.blocks):
                blk.mlp.forward = exact[j]
            z = result['traj'].z_final.detach().cpu().float()
            ids = result['ids'][0].tolist()
            if ref is None:
                ref, ref_ids = z, ids
            valid = [i for i, v in enumerate(ref_ids) if v != tok.pad_token_id]
            finite = bool(torch.isfinite(z).all())
            rec = dict(seed=seed, K=K, condition=arm, text=result['texts'][0], ids=ids, finite=finite,
                       relative_final_rms=float(torch.linalg.vector_norm(z - ref) / torch.linalg.vector_norm(ref)) if finite else float('inf'),
                       agreement=sum(ids[i] == ref_ids[i] for i in valid) / max(1, len(valid)), reference_valid=len(valid),
                       gate_inputs=stats['n'], out_of_range=stats['out'], gen_seconds=result['gen_seconds'])
            records.append(rec)
            print(seed, arm, round(rec['relative_final_rms'], 4), round(rec['agreement'], 4), rec['out_of_range'], flush=True)
            tmp = out.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(protocol='HOLDOUT_ALLBLOCKS.md', fit_kind='wlsr', device=device, rows=records)))
            tmp.replace(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('fits', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--device', default='mps'); p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--arms', nargs='+', default=DEFAULT_ARMS)
    a = p.parse_args(); main(a.root, a.fits, a.out, a.device, a.seeds, arms=a.arms)
