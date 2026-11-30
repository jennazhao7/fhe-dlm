"""Sequence diagram for exact and polynomial gates in one ELF-B block."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

directory = Path(sys.argv[1])
plt.rcParams.update({'font.family': 'DejaVu Serif', 'pdf.fonttype': 42, 'font.size': 8.3})
fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8))
fig.subplots_adjust(left=.02, right=.99, top=.85, bottom=.06, wspace=.14)
for ax, title, gates in zip(axes, ('(a)  Exact client gate', '(b)  Polynomial server gate'),
                            (['Gate branches $a$, $b$', 'Down projection'],
                             ['Gate and down projection'])):
    ax.axis('off')
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_title(title, fontsize=10.5, loc='left', pad=8)
    left, right = .09, .42
    ax.text(left, .94, 'Client', ha='center', weight='bold')
    ax.text(right, .94, 'Server', ha='center', weight='bold')
    names = ['QKV projection', 'Attention output'] + gates
    bottom = .77 - .21 * (len(names)-1) - .08
    ax.vlines([left, right], bottom, .90, color='#888888', lw=.7)
    for i, operation in enumerate(names):
        y = .78 - .21 * i
        for start, end, height in [(left, right, y+.027),(right, left, y-.037)]:
            ax.annotate('', (end,height), (start,height), arrowprops=dict(
                arrowstyle='->', color='#284864', lw=1, shrinkA=0, shrinkB=0, mutation_scale=8))
        ax.text(right+.045, y, operation, va='center', ha='left', fontsize=8.5)
    ax.text(left, .015, f'{len(names)} exchanges', fontsize=8.3, style='italic')
for ext in ('png', 'pdf'):
    fig.savefig(directory / f'protocol.{ext}', dpi=320, facecolor='white')
