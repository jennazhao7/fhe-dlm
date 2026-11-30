"""Figure: held-out gate error by block for each polynomial family (gate_fits_v2.json)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = Path(sys.argv[1])
rows = json.loads((d / 'gate_fits_v2.json').read_text())['rows']
series = [('quad_fixed', 2, 'Block-1 quadratic, reused', '#9AA4AE', '--'),
          ('cheb', 15, 'Chebyshev interpolation, degree 15', '#C8671C', ':'),
          ('wlsr', 2, 'Weighted fit, degree 2', '#7FA3CF', '-'),
          ('wlsr', 7, 'Weighted fit, degree 7', '#2C5F9E', '-'),
          ('wlsr', 15, 'Weighted fit, degree 15', '#1B2430', '-')]
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9})
fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=200)
for kind, deg, label, color, ls in series:
    pts = sorted((r['block'] + 1, r['gate_err']) for r in rows if r['kind'] == kind and r['degree'] == deg)
    ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], ls, color=color, marker='o', ms=3, lw=1.6, label=label)
ax.set_yscale('log'); ax.set_xticks(range(1, 13)); ax.set_xlabel('Transformer block')
ax.set_ylabel('Gate error on held-out seed (%)')
ax.axhline(100, color='#C9CED3', lw=.8)
ax.grid(axis='y', color='#E3E6E9', lw=.6); ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc='upper left', ncol=2)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(d / f'gate_fits.{ext}')
