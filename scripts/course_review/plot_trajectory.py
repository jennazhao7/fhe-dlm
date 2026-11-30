"""Render the full-model state divergence with paired-seed uncertainty."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Serif', 'pdf.fonttype': 42, 'axes.linewidth': .65})

def render(d):
    s=json.loads((d/'findings.json').read_text());tr={(x['K'],x['arm']):x['trace'] for x in s['trajectory']}
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.65),sharey=True,layout='constrained')
    for ax,k in zip(axes,[8,32]):
        for arm,col,ls,label in [('first','#244e70','--','First round only'),('every','#383838','-','Every round')]:
            o=tr[k,arm];x=np.arange(1,k+1)
            a=np.array([v['ci95'] for v in o]);mean=[v['point'] for v in o]
            ax.fill_between(x,a[:,0],a[:,1],color=col,alpha=.15,lw=0)
            ax.plot(x,mean,ls,color=col,lw=2,label=label)
        ax.set_title(f'({chr(97 + (k == 32))})  {k} denoising rounds', loc='left', fontsize=10)
        ax.set_xlabel('Denoising round');ax.set_xticks([1,4,8] if k==8 else [1,8,16,24,32]);ax.set_yscale('log')
        ax.grid(axis='y',color='#D4DAD9',lw=.6);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Relative latent error');axes[0].legend(loc='upper left',fontsize=8,frameon=False)
    for ext in ['png','pdf']:fig.savefig(d/f'elf_state_error.{ext}',dpi=320,bbox_inches='tight')
def plot_judges(directory):
    gpt = json.loads((directory / "elf_quality.json").read_text())
    qwen = json.loads((directory / "elf_quality_qwen.json").read_text())
    fig, ax = plt.subplots(figsize=(6.55, 2.0), layout="constrained")
    conditions = [(8, "first"), (8, "every"), (32, "first"), (32, "every")]
    for source, name, color, shift, marker in [
        (gpt, "GPT-2 Large", "#244e70", .095, "o"),
        (qwen, "Qwen2.5-1.5B", "#383838", -.095, "s"),
    ]:
        ratios = {(r["K"], r["condition"]): r["ppl_ratio"] for r in source["summary"]}
        for index, condition in enumerate(conditions):
            ratio = ratios[condition]
            estimate = ratio["point"]
            low, high = ratio["ci95"]
            ax.errorbar(estimate, 3-index+shift, xerr=[[estimate-low], [high-estimate]],
                        label=name if index == 0 else None, fmt=marker, color=color,
                        markersize=4, capsize=2, linewidth=1.4)
    ax.axvline(1., color="#444444", linestyle="--", linewidth=.8)
    ax.set_yticks([3, 2, 1, 0], ["8 rounds · first only", "8 rounds · every round",
                                  "32 rounds · first only", "32 rounds · every round"])
    ax.set_ylim(-.5, 3.5)
    ax.set_xlabel("Perplexity ratio (polynomial gate / exact ELF-B)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=8,
              borderaxespad=0, frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"elf_judge_ratios.{extension}", dpi=320, bbox_inches="tight")
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);directory=p.parse_args().directory;render(directory);plot_judges(directory)
