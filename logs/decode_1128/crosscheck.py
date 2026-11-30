import collections,json,sys
from math import exp
from pathlib import Path
from statistics import mean
from control import D

summary=json.loads(Path(sys.argv[1]).read_text())
key=lambda c:(c['sampler'],c['steps'],c['top_p'],c['temp'])
teacher={key(r['config']):r for r in summary['settings'] if r['config']['arm']=='teacher'}
matches=[]
for r in summary['settings']:
    c=r['config'];m=r['metrics']
    if c['arm'].startswith('student_') and key(c) in teacher:
        t=teacher[key(c)]
        matches.append((c['arm'],key(c),m['PPL']/t['metrics']['PPL'],r['source'],t['source']))
reversed_rows=[x for x in matches if x[2]<1]
print('exact-setting comparisons',len(matches),'student/teacher minimum',min(x[2] for x in matches))
print('reversals',reversed_rows)
for r in summary['settings']:
    m=r['metrics']
    if m['PPL']<27.07725609 or m['eos']>.5:
        print('inspect',r['source'],r['config']['top_p'],r['config']['temp'],m['PPL'],m['eos'])
