"""Finish Case Z. Apply the same one-extension rule to its newly tested terminal budget."""
from g1_driver import finish, log, summary, D, SOURCE, sync, submit
jobs=['1833159','1833161']
log('BR-Z • Submitted jobs '+', '.join(jobs)+'. The 256-call point uses the G1a overlap policy if all three required temperatures-one points miss H*. Apply at most one extension and never extrapolate.')
finish(jobs)
sync()
path,branch=summary('case_z.json')
assert len(branch['settings'])==65
row=next(r for r in branch['matched'] if r['arm']=='teacher' and r['sampler']=='fixedk' and r['steps']==256)
h=branch['primary']['H']
if row['verdict']=='NO-OVERLAP':
    cond='--top-p 1 --temperature 1.1' if row['H_range'][1]<h else '--top-p .85 .8'
    p=D/'zext'
    p.write_text('run z_teacher256_extension 16 --arm teacher --sampler fixedk --passes 256 '+cond+'\n')
    log(f"Z overlap • At 256 calls, H range {row['H_range'][0]:.3f}–{row['H_range'][1]:.3f} misses H* = {h:.3f}. Apply the single extension {cond}.")
    submit(p,1,SOURCE+'/v2')
    job=(D/'jobs.tsv').read_text().splitlines()[-1].split('\t')[2]
    finish([job])
    sync()
summary('terminal.json')
print('Terminal data ready.',flush=True)
