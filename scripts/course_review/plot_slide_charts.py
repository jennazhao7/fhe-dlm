"""Slide charts as images (native pptx charts do not render in every viewer): error growth and per-block gate fits."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = Path(sys.argv[1])
INK, BLUE, GREY, MUTED = '#171717', '#254B69', '#666666', '#555555'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 13, 'axes.edgecolor': MUTED, 'axes.linewidth': .8,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK})


def style(ax):
    ax.set_yscale('log')
    ax.grid(axis='y', color='#E3E6E9', lw=.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=12)


# Slide 8: latent error over 32 rounds, block-1 quadratic in round 1 only vs every round.
tr = {(r['K'], r['arm']): r['trace'] for r in json.loads((d / 'findings.json').read_text())['trajectory']}
fig, ax = plt.subplots(figsize=(7.4, 4.9), dpi=250)
for arm, color, ls, label in [('first', BLUE, '-', 'Changed in round 1 only'), ('every', GREY, '--', 'Changed every round')]:
    t = tr[32, arm]
    x = range(1, len(t) + 1)
    ax.fill_between(x, [100 * v['ci95'][0] for v in t], [100 * v['ci95'][1] for v in t], color=color, alpha=.15, lw=0)
    ax.plot(x, [100 * v['point'] for v in t], ls, color=color, lw=2.4, label=label)
style(ax)
ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
ax.set_xlabel('Denoising round (of 32)')
ax.set_ylabel('Latent error vs exact (%)')
ax.legend(frameon=False, fontsize=12, loc='upper left')
fig.tight_layout()
fig.savefig(d / 'slide_error_growth.png', facecolor='white')

# Slide 10: held-out gate error per block.
rows = json.loads((d / 'gate_fits_v2.json').read_text())['rows']
fig, ax = plt.subplots(figsize=(8.2, 4.95), dpi=250)
for (kind, deg, label, color, ls, mk) in [('quad_fixed', 2, 'Block-1 quadratic, reused', '#424242', '--', 'x'),
                                         ('cheb', 15, 'Chebyshev interpolation, degree 15', '#A65A33', ':', '^'),
                                         ('wlsr', 7, 'Weighted fit, degree 7', '#829CAA', '-', 's'),
                                         ('wlsr', 15, 'Weighted fit, degree 15', BLUE, '-', 'o')]:
    pts = sorted((r['block'] + 1, 100 * r['gate_err']) for r in rows if r['kind'] == kind and r['degree'] == deg)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=color, marker=mk, ms=5, lw=2, label=label)
style(ax)
ax.set_xticks(range(1, 13))
ax.set_xlabel('Transformer block')
ax.set_ylabel('Gate error on held-out seed (%)')
ax.legend(frameon=False, fontsize=11.5, loc='upper center', bbox_to_anchor=(.5, -.17), ncol=2)
fig.tight_layout()
fig.savefig(d / 'slide_gate_fits.png', facecolor='white')
print('ok')
