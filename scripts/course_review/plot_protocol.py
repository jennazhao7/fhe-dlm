"""Figure: who computes what in one ELF-B block, client gate vs server polynomial gate."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

d = Path(sys.argv[1])
INK, BLUE, OR, BLUEF, ORF = '#1B2430', '#2C5F9E', '#C8671C', '#E6EDF6', '#F7E9DC'
rows = [
    ('Client gate\n(naive baseline)\n4 exchanges', [('c', 'RMSNorm'), ('s', 'QKV\nprojection'), ('c', 'attention'), ('s', 'output\nprojection'),
                                                     ('c', 'residual,\nRMSNorm'), ('s', 'up projection\n(a, b)'), ('c', 'SiLU(a)·b'), ('s', 'down\nprojection'), ('c', 'residual')]),
    ('Polynomial gate\n3 exchanges', [('c', 'RMSNorm'), ('s', 'QKV\nprojection'), ('c', 'attention'), ('s', 'output\nprojection'),
                                      ('c', 'residual,\nRMSNorm'), ('s', 'up projection,\np(a)·b,\ndown projection'), ('c', 'residual')]),
]
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8})
fig, ax = plt.subplots(figsize=(7.2, 2.5), dpi=220)
ax.set_xlim(0, 10.6); ax.set_ylim(-0.25, 2.6); ax.axis('off')
for r, (label, steps) in enumerate(rows):
    y = 1.55 - r * 1.35
    ax.text(0.0, y + 0.3, label, ha='left', va='center', fontsize=8, color=INK, fontweight='bold')
    x = 1.55
    for kind, txt in steps:
        w = 1.25 if kind == 's' and 'p(a)' in txt else 0.9
        srv = kind == 's'
        box = FancyBboxPatch((x, y + (0.0 if srv else 0.35)), w, 0.55 if srv else 0.42, boxstyle='round,pad=0.02,rounding_size=0.06',
                             fc=BLUE if srv else ORF, ec=BLUE if srv else OR, lw=1.0, ls='-' if srv else '--')
        ax.add_patch(box)
        ax.text(x + w / 2, y + (0.275 if srv else 0.56), txt, ha='center', va='center', fontsize=6.4, color='white' if srv else '#7A3A0A')
        x += w + 0.08
ax.text(1.55, 2.5, 'server, on ciphertexts', color=BLUE, fontsize=7.5, fontweight='bold')
ax.text(4.2, 2.5, 'client, after decryption', color=OR, fontsize=7.5, fontweight='bold')
ax.text(1.55, -0.2, 'Each blue box is one exchange: the client encrypts and sends, the server computes and replies.', color='#5A6573', fontsize=7)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(d / f'protocol.{ext}', bbox_inches='tight', transparent=True)
