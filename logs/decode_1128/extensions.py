import json, sys
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
h=s['primary']['H']
plans=[[],[]]; times=[0,0];details=[]
for r in sorted(s['matched'],key=lambda v:-v['steps']):
    if r['verdict']!='NO-OVERLAP' or (r['sampler']!='fixedk' and r['steps']!=32):continue
    arm=r['arm'];stem=arm.replace('student_','');sampler=r['sampler'];steps=r['steps']
    opts=f'--arm {arm} --sampler {sampler} --passes {steps}'
    if r['H_range'][1]<h:
        cond='--temperature 1.1 --top-p 1';secs=steps*2.5+10
    elif r['H_range'][0]>h:
        cond='--top-p .85 .8';secs=steps*7+20
    else:continue
    card=times.index(min(times)); times[card]+=secs
    plans[card].append(f'run ext_{stem}_{sampler}_{steps} 16 {opts} {cond}')
    details.append([arm,sampler,steps,r['H_range'],cond])
for i,plan in enumerate(plans,1):
    Path(f'logs/decode_1128/ext{i}').write_text('\n'.join(plan)+'\n')
print('est seconds',times);print(json.dumps(details,indent=1))
