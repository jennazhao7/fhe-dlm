"""Prepare the case-Z results after checks and sample review. The human-readable verdict follows the measured gate."""
from pathlib import Path
import json, math
from control import ROOT,D

REPORT=ROOT/'results/report_2026-11-29'
DATA=ROOT/'results/plain/decode_grid_1832810_1832806'
s=json.loads((DATA/'summary.json').read_text())
p=s['primary']
h=p['H']; P=p['PPL']
warning='harness not validated against prior runs'
def fmt(v,ci,d=2):
    if v is None: return 'unavailable'
    return f'{v:.{d}f} [{ci[0]:.{d}f}, {ci[1]:.{d}f}]'
def ratio(r):return fmt(r['R'],r['ci95'])
def met(m,k,d=2):return fmt(m[k],m[k+'_ci95'],d)
def get(a,k,method='fixedk'):
    return next(r for r in s['matched'] if r['arm']==a and r['steps']==k and r['sampler']==method)
def raw(a,k=0,draft=0,sampler=None,prob=None):
    if prob is None:prob=p['top_p']
    return next(r['metrics'] for r in s['settings'] if r['config']['arm']==a and r['config']['steps']==k and r['config']['draft']==draft and r['config']['temp']==1 and r['config']['top_p']==prob and (sampler is None or r['config']['sampler']==sampler))
def gap(ref):
    return next(g for g in s['gap_closure'] if g['reference']==ref and g['steps']==32 and g['arm']=='student_late')
def pct(g):
    return fmt(100*g['fraction'],[100*i for i in g['ci95']],1)+'%'
def pstar(a):
    row=s['Pstar'][a];return 'none' if row['Pstar'] is None else f"{row['Pstar']:g} calls"
figures={1:'fig1_ppl_entropy',2:'fig2_matched_rounds',3:'fig3_gap_closure',4:'fig4_sampler'}
def figlink(i):
    return f'[Figure {i}]({figures[i]}.pdf)'
def sect(title,body,fig,caveat):
    return '\n\n## '+title+'\n\n'+body+'\n\n'+f'{figlink(int(fig[0]))}. Caveat — {warning}. '+caveat
def ratios(a):
    rows=[r for r in s['matched'] if r['arm']==a and r['sampler']=='fixedk']
    return '\n'.join(f"| {r['passes']:.0f} | {ratio(r)} | {r['verdict']} | {r['bootstrap_support']:.1%} |" for r in rows)
checks=json.loads((DATA/'ar_checks.json').read_text())
archeck=next(x for x in checks if x['draft']==4 and x['p']==p['top_p'])
names={'teacher':'teacher','student_orig':'original student','student_late':'late-KD student'}
t=get('teacher',32);l=get('student_late',32);o=get('student_orig',32);z=get('teacher',256)
ar=raw('ar_spec',draft=4)
drafts=sorted([r for r in s['ar_sensitivity'] if r['top_p']==p['top_p']],key=lambda r:r['draft'])
best=min(drafts,key=lambda r:r['N_AR'])
crossover=s['teacher_crossover']
if crossover['calls'] is None:
    crossing=f"The grid did not bracket R = 1.10. A crossover and its 95% CI cannot be estimated from the point curve. {100*crossover['bootstrap_support']:.1f}% of bootstrap draws bracketed a crossing."
else:
    crossing='The first downward R = 1.10 crossing occurred at '+fmt(crossover['calls'],crossover['ci95'],1)+f" calls. {100*crossover['bootstrap_support']:.1f}% of bootstrap draws bracketed it."
if z['R'] is None:
    zline=f"At 256 calls, the teacher reached H = {z['H_range'][1]:.3f} at most. The ratio and its CI are unavailable (NO-OVERLAP)."
    decision='The grid found no teacher win. At 256 calls the protocol cannot rank the models at matched diversity.'
elif z['verdict']=='MATCH':
    zline=f"At 256 calls the teacher reached R = {ratio(z)} ({z['verdict']})."
    decision='The teacher needed more calls than primary speculative AR to match its quality on the grid.'
else:
    zline=f"At 256 calls the teacher reached R = {ratio(z)} ({z['verdict']})."
    decision='The teacher missed the quality match even at 256 calls. This model pair does not support the rounds claim.'
assert not s['Pstar']['student_late']['rounds_win'] and not any(r['arm']=='teacher' and r['sampler']=='fixedk' and r['passes']<p['N_AR'] and r['verdict']=='MATCH' for r in s['matched'])
R='# 256-token decoding at matched diversity\n\n'
lines=[f'**Case Z.** {decision}',f"**First matching call count (P\\*).** Teacher {pstar('teacher')}, original student {pstar('student_orig')}, late-KD student {pstar('student_late')}.",f"**Speculative AR.** Draft 4 used {fmt(p['N_AR'],p['N_AR_ci95'],1)} target calls at H\\* = {fmt(h,p['H_ci95'],3)} nats.",f"**Headline ratio.** At 33 calls, teacher R = {ratio(t)} and late-KD student R = {ratio(l)}. {zline}",f'**Scope.** Plaintext generation; {warning}. Brackets give 95% sequence-bootstrap intervals.']
R+='  \n'.join(lines)
R+=sect('The AR operating point sets the diversity target',
        f"Of the three draft-4 settings, top_p = {p['top_p']:g} gave the entropy closest to the specified 4.64-nat reference. Its judge PPL was {fmt(P,p['PPL_ci95'],1)}. At the same top_p, the draft-4 to plain-AR PPL ratio was {fmt(archeck['ratio'],archeck['ci95'])}. The 64-sequence preflight CI also included 1. Every proposal was accepted in the identical-draft unit test.",
        '1','The judge belongs to the GPT-2 family. The real-text point serves as a reference. The open diamond marks the temperature-1.1 extension.')
R+=sect('The teacher did not beat AR on rounds at matched quality',
        f'{zline} {crossing}\n\n| Teacher calls | Ratio to AR [95% CI] | Verdict | Draws with entropy support |\n|---:|---|---|---:|\n'+ratios('teacher'),
        '2','Teacher matching at 33, 65, 129 and 256 calls uses the temperature-1.1 extension. The bootstrap holds the linear interpolation rule fixed. The line connects tested budgets. A missing ratio means the available entropies missed the allowed range. Hollow markers use a measured endpoint within 0.03 nats.')
body=f"At 32 denoising steps (33 calls), the original student had R = {ratio(o)}. Late-state distillation gave R = {ratio(l)}. It closed {pct(gap('ar_spec'))} of the original log-PPL gap to AR."
try:body+=f" At the same call count, it closed {pct(gap('teacher'))} of the gap to the MDLM teacher."
except StopIteration:body+=' Teacher gap closure was unavailable because the 32-step teacher lacked entropy overlap.'
R+=sect('Late-state distillation left a large quality gap',body,'3','One training run supplied each student checkpoint. The intervals measure sampling uncertainty for those checkpoints.')
brows=[]
for a in names:
    m1=raw(a,32,sampler='ancestral');m2=raw(a,32,sampler='fixedk')
    brows.append(f"| {names[a].capitalize()} | {met(m1,'PPL',1)} | {met(m2,'PPL',1)} | {m1['H']:.3f} / {m2['H']:.3f} |")
R+=sect('Both samplers put the teacher ahead of the students at the same top_p',
        f"At 32 denoising steps and top_p = {p['top_p']:g}, the common harness gave the following PPLs. Each sampler used one extra call to pin the first token.\n\n| Model | Ancestral PPL [95% CI] | Fixed-k PPL [95% CI] | H in the same order |\n|---|---:|---:|---|\n"+'\n'.join(brows),
        '4','The sampler settings have different measured entropies. Use the matched fixed-k estimates in Figure 2 for the claim.')
R+=sect('The AR draft length changes the target-call count',
        f"At the selected top_p, draft {best['draft']} had the lowest observed mean, {fmt(best['N_AR'],best['ci95'],1)} verifier calls per 256 tokens. The main decision uses the prespecified draft size of 4.\n\n| Draft length | Verifier calls [95% CI] | Observed H [95% CI] |\n|---:|---:|---:|\n"+'\n'.join(f"| {a['draft']} | {fmt(a['N_AR'],a['ci95'],1)} | {met(raw('ar_spec',draft=a['draft']),'H',3)} |" for a in drafts),
        '2 (primary AR point)','Drafts target the same truncated distribution. A verifier call omits draft work. Round counts alone do not measure encrypted latency.')
m={a['draft']:a for a in s['ar_calls_at_Hstar']}
fast=min((a for a in m.values() if a['calls'] is not None),key=lambda a:a['calls'])
diff=s['ar_draft16_minus_8_at_Hstar']
R+=f"\n\nMatching the observed entropy gives draft 8 {fmt(m[8]['calls'],m[8]['ci95'],1)} and draft 16 {fmt(m[16]['calls'],m[16]['ci95'],1)} calls. The lowest point estimate belongs to draft {fast['draft']}. Draft 16 minus draft 8 is {fmt(diff['estimate'],diff['ci95'],1)} calls. "
if diff['ci95'][0]<=0<=diff['ci95'][1]:R+='The interval includes zero. These data do not resolve a winner between the two draft lengths.'
R+=' The interpolation uses mean calls, with the same entropy tolerance and bootstrap as the quality analysis.'
R+='\n\n## Method and scope\n\n'
R+='We generated 128 unconditional sequences of 256 tokens per setting, starting at seed 5000. GPT-2-large scored tokens 2 through 256. PPL is the exponential of the mean sequence NLL. H is mean within-sequence unigram entropy in nats. We interpolated log PPL between measured points in entropy order. For each of 2,000 bootstrap draws, we resampled sequences within each setting and repeated the interpolation at the resampled AR entropy. Intervals use the draws with support. Table entries give their fraction.\n\n'
R+='MATCH requires R ≤ 1.10 and an upper 95% limit ≤ 1.25. NEAR requires R ≤ 1.50 without a MATCH. MISS means R > 1.50. A round win requires MATCH below the draft-4 mean call count. At 256 fixed-k steps, one pin plus 255 single-token reveals uses 256 calls.\n\n'
R+='The comparison uses plaintext and a GPT-2-family judge. Each student method has one training run. We did not benchmark end-to-end wall-clock latency in plaintext or under encryption. An FHE diffusion pass and an FHE AR verification pass have different costs. '
if (REPORT/'projected_cost.md').exists():R+='The optional server estimates are [projected from the cost model, not measured](projected_cost.md).'
R+='\n\n## Gate decisions and deviations\n\n'
R+='- Both ancestral checks passed. The pinned fixed-k check missed its ±10% tolerance after a seed-policy retest. The unpinned diagnostic identified the position-zero policy as material. All reported comparisons use the same new harness.\n'
R+='- The earlier job scripts reserved four cards. To honor the one-card limit, each new job requested the named working card and selected its UUID by PCI bus. We used isolated source copies because the Mac and CRC copies of the ancestral sampler differed.\n'
R+='- The grid started as soon as preflight finished. We retained every base setting. The validation smoke test used independent seed streams 5300 and 5400. The seed-11 historical check was confined to preflight.\n'
R+='- G1a added only the specified entropy settings for unsupported curves. Curves within the 0.03-nat buffer use the nearest measured endpoint. We did not extend a fitted line outside its observed range.\n'
R+='- Case Z reused the existing draft-8 samples. It added one draft-16 point at 0.95 because that draft’s observed entropy at 0.9 fell 0.066 nats below H*. The new point permits interpolation to H*. The 256-call teacher also needed the single temperature extension to reach H*. Case Z ends without student training or seed-7000 confirmation.\n'
R+=(D/'terminal_notes.md').read_text()
R+='\nSee [all setting metrics](tables.md), the [analysis JSON](../plain/decode_grid_1832810_1832806/summary.json), [per-sequence outputs](../plain/decode_grid_1832810_1832806/raw), and the [decision log](../../DECISIONS.md).\n'
(REPORT/'RESULTS.md').write_text(R)
slide=[
('At 256 tokens, the paper claim requires a quality match before a rounds win.', 'Figure 2', 'Count all DLM calls and AR target verifications. A smaller count matters only if the model reaches the quality threshold.'),
('Speculative AR sets the target diversity.', 'Figure 1',f"Draft 4 at top_p {p['top_p']:g} gives H* = {fmt(h,p['H_ci95'],3)} and PPL = {fmt(P,p['PPL_ci95'],1)}."),
('A common first-token rule changes the validation result.', 'Figure 4','Two ancestral checks passed. Fixed-k missed the historical tolerance after the pin and seed checks. Label every new result “harness not validated against prior runs.”'),
('At 33 calls, the teacher and both students miss the quality target.', 'Figure 2',f"Teacher R = {ratio(t)}, original student R = {ratio(o)}, late-KD student R = {ratio(l)}."),
('Late-state distillation closes part of the student gap.', 'Figure 3',body),
('More teacher calls do not establish a rounds win.', 'Figure 2',zline+' '+crossing),
('Draft length changes the AR comparison budget.', 'Figure 2 and the draft-length table',f"Draft 4 took {fmt(p['N_AR'],p['N_AR_ci95'],1)} verifier calls. Draft {best['draft']} had the lowest observed mean at the shared sampling setting, {fmt(best['N_AR'],best['ci95'],1)}. At matched observed entropy, draft 16 minus draft 8 took {fmt(diff['estimate'],diff['ci95'],1)} calls."),
('These plaintext measurements leave encrypted cost and human quality open.', 'Figures 1 and 2','Plaintext only. The GPT-2-large judge is related to the AR target. One training run per method. End-to-end wall-clock latency was not measured. A DLM pass and an AR verify pass have different FHE costs.'),
('The next quality test belongs at the teacher level.', 'Figure 2', decision+' Screen a new teacher on the same entropy and call grid before another student training run.')]
out='# Slide outline\n\n256-token matched-diversity comparison. All findings carry the label **harness not validated against prior runs**.\n'
for i,(title,figure,desc) in enumerate(slide,1):
    for num in figures:
        figure=figure.replace(f'Figure {num}',figlink(num))
    if figure=='Figures 1 and 2':figure=figlink(1)+' and '+figlink(2)
    out+=f'\n## {i}. {title}\n\n{desc}\n\nVisual — {figure}.\n' 
(REPORT/'SLIDES_OUTLINE.md').write_text(out)
