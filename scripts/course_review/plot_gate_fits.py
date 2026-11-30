"""Figure: held-out gate error by block for each polynomial family (gate_fits_v2.json)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = Path(sys.argv[1])
rows = json.loads((d / 'gate_fits_v2.json').read_text())['rows']
series = [('quad_fixed', 2, 'Block-1 quadratic, reused', '#585858', '--'),
          ('cheb', 15, 'Chebyshev interpolation, degree 15', '#a05b30', ':'),
          ('wlsr', 2, 'Weighted fit, degree 2', '#64899d', '-'),
          ('wlsr', 7, 'Weighted fit, degree 7', '#224f75', '-'),
          ('wlsr', 15, 'Weighted fit, degree 15', '#161616', '-')]
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(6.4, 3.1), dpi=320)
for (kind, deg, label, color, ls), marker in zip(series, ('x', '+', '^', 's', 'o')):
    pts = sorted((r['block'] + 1, r['gate_err']) for r in rows if r['kind'] == kind and r['degree'] == deg)
    ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], ls, color=color, marker=marker, ms=3.5, lw=1.3, label=label)
ax.set_yscale('log'); ax.set_xticks(range(1, 13)); ax.set_xlabel('Transformer block')
ax.set_ylabel('Relative gate error (%)')
ax.axhline(100, color='#C9CED3', lw=.8)
ax.grid(axis='y', color='#E3E6E9', lw=.6); ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc='lower left', bbox_to_anchor=(0, 1.015), ncol=2, borderaxespad=0)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(d / f'gate_fits.{ext}')
