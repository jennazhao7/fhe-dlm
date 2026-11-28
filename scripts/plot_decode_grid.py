"""Render the four plaintext decoding figures from the measured grid summary."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, GREY, GRID = "#fcfcfb","#0b0b0b","#52514e","#e4e3df"
BASE=["teacher","student_orig","student_late"]
COLORS={k:v for k,v in zip(BASE,["#2a78d6","#eb6834","#1baf7a"])}
COLORS["ar_spec"]="#946300"
LABEL=dict(teacher="Teacher",student_orig="Original student",student_late="Late-KD student",ar_spec="Speculative AR")

def label(arm):
    if arm in LABEL: return LABEL[arm]
    p=Path(arm)
    return f"{p.parent.name} {p.stem}"

def style(ax):
    ax.set_facecolor(SURFACE)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis="y",color=GRID,linewidth=.8);ax.set_axisbelow(True)

def save(fig,out,name):
    fig.tight_layout(pad=1.25)
    for ext in ('pdf','png'):
        fig.savefig(out/(name+'.'+ext),dpi=210,facecolor=SURFACE,bbox_inches='tight')
    plt.close(fig)

def series_key(row):
    return row['config']['checkpoint'] or row['config']['arm']

def draw(report,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.edgecolor':GREY,'font.family':'DejaVu Sans',
                         'axes.labelcolor':INK,'pdf.fonttype':42,'figure.facecolor':SURFACE})
    primary=report['primary'];p0=primary['top_p'];hstar=primary['H']
    settings=report['settings']
    ref=json.loads((Path(__file__).resolve().parents[1]/'results/plain/e2_entropy.json').read_text())['reference_text']
    fig,ax=plt.subplots(figsize=(6.6,4.4));style(ax)
    for arm in BASE+['ar_spec']:
        pts=[r for r in settings if series_key(r)==arm and
             ((r['config']['sampler']=='fixedk' and r['config']['steps']==32) or
              (arm=='ar_spec' and r['config']['draft']==4))]
        pts.sort(key=lambda r:r['metrics']['H'])
        if pts:
            ax.plot([r['metrics']['H'] for r in pts],[r['metrics']['PPL'] for r in pts],
                    'o-',color=COLORS[arm],label=label(arm),linewidth=1.8,markersize=4)
            for r in pts:
                if r['config']['temp'] != 1:
                    ax.scatter(r['metrics']['H'],r['metrics']['PPL'],marker='D',s=26,
                               facecolor=SURFACE,edgecolor=COLORS[arm],zorder=3)
    ax.axvline(hstar,color=GREY,ls=':',label='Selected AR entropy')
    ax.scatter(ref['gen_unigram_entropy'],ref['gen_ppl_gpt2_large'],marker='x',s=42,c=INK,label='WikiText reference')
    ax.set_yscale('log')
    ax.set(xlabel='Mean per-sequence unigram entropy (nats)',ylabel='Generation perplexity (log scale)',
           title='Quality and diversity at 32 denoising steps')
    ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(0.5,-0.20))
    save(fig,out,'fig1_ppl_entropy')
    fig,ax=plt.subplots(figsize=(7.2,4.1));style(ax)
    arms=BASE+sorted({r['arm'] for r in report['matched']}-set(BASE))
    palette=['#734b9b','#8f505a','#47717e','#73672c','#596083','#888888','#b26335']
    for i,arm in enumerate(arms):
        pts=sorted((r for r in report['matched'] if r['arm']==arm and r['sampler']=='fixedk'),key=lambda r:r['passes'])
        if not pts: continue
        color=COLORS.get(arm,palette[(i-len(BASE))%len(palette)])
        xs=[r['passes'] for r in pts]; ys=[r.get('PPL',np.nan) for r in pts]
        ax.plot(xs,ys,'o-',color=color,label=label(arm),markersize=4)
        for x,y,r in zip(xs,ys,pts):
            if r.get('PPL'):
                ax.vlines(x,*r['ppl_ci95'],color=color,alpha=.7,lw=1)
                if r['endpoint']:
                    ax.scatter(x,y,facecolor=SURFACE,edgecolor=color,s=20,zorder=3)
    ax.errorbar(primary['N_AR'],primary['PPL'],
                xerr=[[primary['N_AR']-primary['N_AR_ci95'][0]],[primary['N_AR_ci95'][1]-primary['N_AR']]],
                yerr=[[primary['PPL']-primary['PPL_ci95'][0]],[primary['PPL_ci95'][1]-primary['PPL']]],
                fmt='D',color=COLORS['ar_spec'],label='Speculative AR',capsize=2)
    ax.annotate(f"{primary['N_AR']:.1f} calls",(primary['N_AR'],primary['PPL']),
                xytext=(0,9),textcoords='offset points',ha='center',fontsize=8,color=COLORS['ar_spec'])
    ax.set_xscale('log',base=2);ax.set_yscale('log')
    ticks=sorted({int(r['passes']) for r in report['matched'] if r['sampler']=='fixedk'})
    ax.set_xticks(ticks,labels=list(map(str,ticks)))
    ax.set(xlabel='Model calls per sequence, including the DLM position-zero call',ylabel='Entropy-matched perplexity (log scale)',
           title='Generation quality versus model calls at the selected AR entropy')
    ax.legend(frameon=False,fontsize=8,ncol=2)
    save(fig,out,'fig2_matched_rounds')
    fig,ax=plt.subplots(figsize=(7.2,3.8));style(ax)
    groups=[a for a in arms if a!='teacher']
    for i,reference in enumerate(('teacher','ar_spec')):
        v=[];lo=[];hi=[]
        for arm in groups:
            r=next((g for g in report['gap_closure'] if g['arm']==arm and g['reference']==reference and g['steps']==32),None)
            v.append(r['fraction']*100 if r else np.nan)
            lo.append(r['ci95'][0]*100 if r else np.nan); hi.append(r['ci95'][1]*100 if r else np.nan)
        xs=np.arange(len(v))+(i-.5)*.34
        ax.bar(xs,v,width=.33,color=['#2a78d6','#eb6834'][i],label='To '+label(reference).lower())
        ax.vlines(xs,lo,hi,colors=INK,linewidth=1)
        for x,y in zip(xs,v):
            if not np.isfinite(y):ax.text(x,0,'n/a',ha='center',va='bottom',fontsize=7,rotation=90)
    ax.axhline(0,color=GREY,lw=.7)
    if 'student_orig' in groups:
        ax.annotate('0% by definition',(groups.index('student_orig'),0),xytext=(0,5),
                    textcoords='offset points',ha='center',fontsize=8,color=GREY)
    ax.set_xticks(np.arange(len(groups)),[label(a) for a in groups],
        rotation=15 if len(groups)>3 else 0)
    ax.set(ylabel='Original log-perplexity gap closed (%)',title='Student gap closure at 32 fixed-k steps and matched entropy')
    ax.legend(frameon=False,fontsize=8)
    save(fig,out,'fig3_gap_closure')
    fig,ax=plt.subplots(figsize=(6.4,3.8));style(ax)
    for i,samp in enumerate(('ancestral','fixedk')):
        for j,arm in enumerate(BASE):
            r=next((r for r in settings if series_key(r)==arm and r['config']['sampler']==samp and
                    r['config']['steps']==32 and r['config']['top_p']==p0 and r['config']['temp']==1),None)
            if not r: continue
            m=r['metrics']; x=j+(i-.5)*.18
            ax.vlines(x,*m['PPL_ci95'],color=INK,lw=.9)
            ax.scatter(x,m['PPL'],marker=['s','o'][i],color=['#eb6834','#2a78d6'][i],label=samp if j==0 else None)
    ax.set_yscale('log');ax.set_xticks(range(3),[label(a) for a in BASE])
    ax.set(ylabel='Generation perplexity (log scale)',title=f'Ancestral and fixed-k sampling at 32 steps and top_p = {p0:g}')
    ax.legend(frameon=False);save(fig,out,'fig4_sampler')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('summary',type=Path);ap.add_argument('out',type=Path)
    a=ap.parse_args();draw(json.loads(a.summary.read_text()),a.out)
