import json,sys
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
for r in s['matched']:
    if r['sampler']!='fixedk':continue
    point='—' if r['R'] is None else f"{r['R']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"
    print(f"| {r['arm']} | {r['passes']:.0f} | {point} | {r['verdict']} | {r['bootstrap_support']:.1%} |")
print('At top_p',s['primary']['top_p'])
for r in s['settings']:
 c=r['config'];m=r['metrics']
 if c['steps']==32 and c['top_p']==s['primary']['top_p'] and c['temp']==1:
    print(c['arm'],c['sampler'],m['PPL'],m['PPL_ci95'],m['H'],m['rep4'])
print('Gap',[(g['reference'],g['fraction'],g['ci95']) for g in s['gap_closure'] if g['arm']=='student_late' and g['steps']==32])
