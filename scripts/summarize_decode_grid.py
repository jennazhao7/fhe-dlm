"""Summarize complete settings and compare arms at speculative AR's operating entropy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

DRAWS = 2000
METRICS = ('nll','H','rep4','eos','passes')


def extract(directory, prefix='', seed=5000):
    settings = []
    for path in sorted(directory.glob('*.json')):
        if prefix and not path.name.startswith(prefix):
            continue
        for result in json.loads(path.read_text()).get('settings',{}).values():
            config = result['config']
            if config['seed'] != seed or config['repro']:
                continue
            rows = result['rows']
            assert len(rows) == config['n']
            assert all(len(r['tokens']) == 256 for r in rows)
            settings.append((config, np.array([[r[k] for k in METRICS] for r in rows]),path.name,result['job']))
    return settings


def verdict(point, ci):
    if point <= 1.10 and ci[1] <= 1.25:
        return 'MATCH'
    return 'NEAR' if point <= 1.50 else 'MISS'


def interpolate(h, y, target):
    # Sort each bootstrap replicate independently; curve points may swap order.
    order = np.argsort(h,axis=0)
    h = np.take_along_axis(h,order,axis=0)
    y = np.take_along_axis(y,order,axis=0)
    hi = np.minimum((h < target).sum(0),len(h)-1)
    lo = np.maximum(hi-1,0)
    col = np.arange(h.shape[1])
    dx = h[hi,col]-h[lo,col]
    weight = np.divide(target-h[lo,col],dx,out=np.zeros_like(dx),where=dx>0).clip(0,1)
    result = (1-weight)*y[lo,col] + weight*y[hi,col]
    result[(target < h[0]-.03) | (target > h[-1]+.03)] = np.nan
    return result


def interval(x):
    return np.quantile(x[np.isfinite(x)], [.025,.975]).tolist() if np.isfinite(x).any() else [None,None]


def crossings(counts,ratios):
    """Interpolate the first downward crossing in log calls, with no extrapolation."""
    crossings=np.full(ratios.shape[1],np.nan)
    for i in range(1,len(counts)):
        left,right=ratios[i-1],ratios[i]
        hit=(left>1.10)&(right<=1.10)&~np.isfinite(crossings)&np.isfinite(left)&np.isfinite(right)
        weight=(left[hit]-1.10)/(left[hit]-right[hit])
        crossings[hit]=np.exp(np.log(counts[i-1])+weight*np.log(counts[i]/counts[i-1]))
    return crossings


def run(settings,primary_p=None):
    rng=np.random.default_rng(20261128)
    data=[]; public=[]
    keys=set()
    for cfg,x,filename,job in settings:
        key=(cfg['checkpoint'] or cfg['arm'],cfg['sampler'],cfg['steps'],cfg['draft'],cfg['top_p'],cfg['temp'])
        if key in keys:
            raise ValueError(f'duplicate setting {key}')
        keys.add(key)
        means=np.vstack([x.mean(0),x[rng.integers(len(x),size=(DRAWS,len(x)))].mean(1)])
        data.append((cfg,means))
        stats={}
        for j,k in enumerate(('PPL',*METRICS[1:])):
            col=means[:,j] if j else np.exp(means[:,j])
            stats[k]=float(col[0])
            stats[k+'_ci95']=interval(col[1:])
        public.append(dict(config=cfg,metrics=stats,source=filename,job=job))
    ar=[(cfg,m) for cfg,m in data if cfg['arm']=='ar_spec' and cfg['draft']==4]
    if primary_p is not None:
        ar=[(c,m) for c,m in ar if c['top_p']==primary_p]
    if not ar:
        return dict(settings=public,matched=[])
    ac,am=min(ar,key=lambda row:abs(row[1][0,1]-4.64))
    hstar, ar_nll=am[:,1],am[:,0]
    curves={}
    for c,m in data:
        if c['arm'].startswith('ar_'):
            continue
        key=(c['checkpoint'] or c['arm'],c['sampler'],c['steps'])
        curves.setdefault(key,[]).append(m)
    matched=[]; matched_nll={}
    for (arm,sampler,steps),ms in curves.items():
        h=np.asarray([m[:,1] for m in ms]); y=np.asarray([m[:,0] for m in ms])
        est=interpolate(h,y,hstar); ratio=np.exp(est-ar_nll)
        row=dict(arm=arm,sampler=sampler,steps=steps,passes=float(ms[0][0,4]),
                 H_range=[float(h[:,0].min()),float(h[:,0].max())],
                 endpoint=bool(hstar[0]<h[:,0].min() or hstar[0]>h[:,0].max()),
                 bootstrap_support=float(np.isfinite(est[1:]).mean()))
        if np.isfinite(est[0]) and np.isfinite(est[1:]).any():
            ci=interval(ratio[1:])
            row.update(R=ratio[0],ci95=ci,verdict=verdict(ratio[0],ci),
                       PPL=math.exp(est[0]),ppl_ci95=interval(np.exp(est[1:])))
            matched_nll[arm,sampler,steps]=est
        else:
            row.update(R=None,ci95=[None,None],verdict='NO-OVERLAP')
        matched.append(row)
    wins={}
    for arm in {r['arm'] for r in matched}:
        matches=[r for r in matched if r['arm']==arm and r['sampler']=='fixedk' and r['verdict']=='MATCH']
        best=min(matches,key=lambda r:r['passes']) if matches else None
        wins[arm]=dict(Pstar=best['passes'] if best else None,steps=best['steps'] if best else None,
                       rounds_win=bool(best and best['passes']<am[0,4]))
    gaps=[]
    for (arm,s,k),v in matched_nll.items():
        if s!='fixedk' or arm=='teacher' or ('student_orig',s,k) not in matched_nll:continue
        baseline=matched_nll['student_orig',s,k]
        for ref,b in [('teacher',matched_nll.get(('teacher',s,k))),('ar_spec',ar_nll)]:
            if b is None or baseline[0]<=b[0]:continue
            with np.errstate(invalid='ignore',divide='ignore'):
                gap=(baseline-v)/(baseline-b)
            gaps.append(dict(arm=arm,reference=ref,steps=k,fraction=gap[0],ci95=interval(gap[1:])))
    ar_sensitivity=[dict(top_p=r['config']['top_p'],draft=r['config']['draft'],
                         N_AR=r['metrics']['passes'],ci95=r['metrics']['passes_ci95'])
                    for r in public if r['config']['arm']=='ar_spec']
    matched_ar=[]
    ar_calls={}
    for draft in sorted({c['draft'] for c,m in data if c['arm']=='ar_spec'}):
        ms=[m for c,m in data if c['arm']=='ar_spec' and c['draft']==draft]
        calls=am[:,4] if draft==4 else interpolate(np.array([m[:,1] for m in ms]),
                                                    np.array([m[:,4] for m in ms]),hstar)
        ar_calls[draft]=calls
        matched_ar.append(dict(draft=draft,calls=float(calls[0]) if np.isfinite(calls[0]) else None,
                               ci95=interval(calls[1:]),support=float(np.isfinite(calls[1:]).mean())))
    draft_difference=None
    if 8 in ar_calls and 16 in ar_calls:
        delta=ar_calls[16]-ar_calls[8]
        draft_difference=dict(estimate=float(delta[0]) if np.isfinite(delta[0]) else None,
                              ci95=interval(delta[1:]),support=float(np.isfinite(delta[1:]).mean()))
    tc=sorted((r for r in matched if r['arm']=='teacher' and r['sampler']=='fixedk'),key=lambda r:r['passes'])
    crossover=None
    if len(tc)>1:
        calls=np.array([r['passes'] for r in tc])
        ratios=np.array([np.exp(matched_nll.get(('teacher','fixedk',r['steps']),
                                                 np.full_like(ar_nll,np.nan))-ar_nll) for r in tc])
        crossing=crossings(calls,ratios)
        crossover=dict(calls=float(crossing[0]) if np.isfinite(crossing[0]) else None,
                       ci95=interval(crossing[1:]),bootstrap_support=float(np.isfinite(crossing[1:]).mean()))
    protocol=dict(length=256,judge='openai-community/gpt2-large',scored_tokens='2 through 256',
                  bootstrap_draws=DRAWS,bootstrap_seed=20261128,entropy_tolerance_nats=0.03,
                  reference_entropy=4.64,primary_draft_size=4,
                  interpolation='linear in mean NLL versus entropy; nearest endpoint within tolerance',
                  ci95='percentile interval over bootstrap draws with entropy support',
                  match_ratio_max=1.10,match_ci_upper_max=1.25,near_ratio_max=1.50)
    return dict(protocol=protocol,settings=public,matched=sorted(matched,key=lambda r:(r['arm'],r['sampler'],r['steps'])),
                primary=dict(top_p=ac['top_p'],H=hstar[0],H_ci95=interval(hstar[1:]),
                             PPL=math.exp(ar_nll[0]),PPL_ci95=interval(np.exp(ar_nll[1:])),
                             N_AR=am[0,4],N_AR_ci95=interval(am[1:,4])),
                Pstar=wins,gap_closure=gaps,ar_sensitivity=ar_sensitivity,ar_calls_at_Hstar=matched_ar,
                ar_draft16_minus_8_at_Hstar=draft_difference,teacher_crossover=crossover)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=5000);p.add_argument('--primary-p',type=float)
    a=p.parse_args()
    report=run(extract(a.directory,seed=a.seed),a.primary_p)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
