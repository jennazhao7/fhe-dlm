import json,re,struct,subprocess
from pathlib import Path
from control import ROOT
report=ROOT/'results/report_2026-11-29'
data=ROOT/'results/plain/decode_grid_1832810_1832806'
s=json.loads((data/'summary.json').read_text())
assert len(s['settings'])==67
assert {r['config']['n'] for r in s['settings']}=={128}
assert len(s['matched'])==16
assert len(s['ar_sensitivity'])==11
assert all(r['verdict']=='MISS' for r in s['matched'] if r['sampler']=='fixedk')
assert all(c['calls'] for c in s['ar_calls_at_Hstar'])
assert len(list(report.glob('fig*.pdf')))==len(list(report.glob('fig*.png')))==4
for name in report.glob('fig*.png'):
    with name.open('rb') as f:
        assert f.read(8)==b'\x89PNG\r\n\x1a\n'
        f.seek(16);w,h=struct.unpack('>II',f.read(8));assert w>=1100 and h>=650
    assert name.with_suffix('.pdf').read_bytes().startswith(b'%PDF-')
for md in report.glob('*.md'):
    for link in re.findall(r'\]\(([^)]+)\)',md.read_text()):
        assert (md.parent/link).exists(),(md,link)
slides=(report/'SLIDES_OUTLINE.md').read_text()
assert len(re.findall(r'^## \d+\.',slides,re.M))==9
tables=(report/'tables.md').read_text()
assert len([ln for ln in tables.split('## Entropy-matched')[0].splitlines() if ln.startswith('| ')])-1==67
print('Verified 67 table rows, 16 arm/sampler/budget comparisons, all AR draft budgets, four figure pairs, nine slides and all report links.')
