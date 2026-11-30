"""Finish the base workers, audit their outputs, and launch the prescribed G1a extensions."""
from pathlib import Path
import datetime
import json
import subprocess
import sys
import time

from control import D, ROOT, SOURCE, CST, watch, sync, submit

def log(note):
    stamp=datetime.datetime.now(CST).strftime('%H:%M CST')
    with (ROOT/'DECISIONS.md').open('a') as f:
        print(f'- {stamp} • {note}',file=f)
    print(stamp,note,flush=True)

def finish(job_ids):
    last_activity=time.monotonic()
    signature=None
    while True:
        watch(job_ids,55)
        result=(D/'watch.out').read_text()
        if all(f'FINISHED {j}' in result for j in job_ids):
            return
        for j in job_ids:
            if f'FINISHED {j}' not in result and not any(line.lstrip().startswith(j+' ') for line in result.splitlines()):
                raise RuntimeError(f'Worker {j} exited without completion marker. Inspect the scheduler and job output.')
        stages=result.split('== ',1)[-1]
        if stages!=signature:
            signature=stages
            last_activity=time.monotonic()
        if time.monotonic()-last_activity>1140:
            raise RuntimeError('Worker output has stalled. Check individual workers before recovery.')

def summary(name):
    path=D/name
    subprocess.run([sys.executable,ROOT/'scripts/summarize_decode_grid.py',D/'raw',path],check=True)
    return path,json.loads(path.read_text())

if __name__=='__main__':
    finish(['1832810','1832806'])
    sync()
    path,base=summary('base.json')
    assert len(base['settings'])==57
    subprocess.run(['python3',D/'audit.py'],check=True)
    subprocess.run(['python3',D/'extensions.py',path],check=True)
    lacking=[f"{r['arm']}/{r['sampler']}/{r['steps']} (H {r['H_range'][0]:.3f}–{r['H_range'][1]:.3f})" for r in base['matched'] if r['verdict']=='NO-OVERLAP']
    log('S1 / G1a • Received all 57 base settings, each with 128 sequences. No grid cuts. H* = %.4f. One extension for each unsupported curve: %s.'%(base['primary']['H'],', '.join(lacking) or 'none'))
    workers=[]
    for card in (1,2):
        plan=D/f'ext{card}'
        if plan.read_text().strip():
            submit(plan,card,SOURCE+'/v2')
            workers.append((D/'jobs.tsv').read_text().splitlines()[-1].split('\t')[2])
    if workers:
        log('G1a • Submitted '+', '.join(workers)+'. Use temperature 1.1 if the curve is below the target; use top_p 0.85 and 0.8 if it is above.')
        finish(workers)
    sync()
    path,extended=summary('extended.json')
    print('G1 decision ready:',path,flush=True)
