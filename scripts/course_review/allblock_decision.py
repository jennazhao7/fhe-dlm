"""Apply the all-block acceptance rule (HOLDOUT_ALLBLOCKS*.md) to every arm of one run."""
import argparse
import json
from pathlib import Path

from aggregate import interval

ARMS = ('p15_all', 'p7_all', 'p7_late', 'p2_late')
# Exchanges per generation for one 12-block forward per round plus the exact decoder call,
# using the measured 4 exchanges per block with a client gate and 3 with a server polynomial.
ROUNDS = 32
SERVER_ROUNDS = {'exact': 0, 'p15_all': 32, 'p7_all': 32, 'p7_late': 8, 'p2_late': 8, 'p15_late': 8, 'p15_last16': 16, 's15_all': 32, 's15_late': 8, 's7_late': 8}


def exchanges(arm):
    s = SERVER_ROUNDS[arm]
    return 12 * (4 * (ROUNDS - s) + 3 * s) + 12 * 4


def evaluate(directory, tag, seeds):
    gen = json.loads((directory / f'elf_allblocks{tag}.json').read_text())
    scores = {j: json.loads((directory / f'elf_allblocks{tag}_{j}.json').read_text()) for j in ('gpt', 'qwen')}
    rows = gen['rows']
    arms = [a for a in dict.fromkeys(r['condition'] for r in rows) if a != 'exact']
    assert sorted({r['seed'] for r in rows}) == seeds and len(rows) == (len(arms) + 1) * len(seeds)
    ent = {(r['seed'], r['condition']): r['entropy'] for r in scores['gpt']['sequences']}
    out = {'seeds': [seeds[0], seeds[-1]], 'pairs': len(seeds), 'exchanges_exact': exchanges('exact'), 'arms': {}}
    for arm in arms:
        summ = {j: next(s for s in d['summary'] if s['condition'] == arm) for j, d in scores.items()}
        e = interval([ent[s, arm] - ent[s, 'exact'] for s in seeds])
        mine = [r for r in rows if r['condition'] == arm]
        limits = {j: summ[j]['ppl_ratio']['ci95'][1] <= 1.10 for j in summ}
        limits['entropy'] = e['ci95'][0] >= -.10
        out['arms'][arm] = dict(
            ppl_ratio={j: summ[j]['ppl_ratio'] for j in summ}, ppl={j: summ[j]['ppl'] for j in summ},
            entropy_change=e, agreement=summ['gpt']['agreement'], state_error=summ['gpt']['relative_final_rms'],
            rep4=summ['gpt']['rep4'], all_finite=all(r['finite'] for r in mine),
            out_of_range_total=sum(r['out_of_range'] for r in mine), gate_inputs_total=sum(r['gate_inputs'] for r in mine),
            runs_with_out_of_range=sum(r['out_of_range'] > 0 for r in mine),
            exchanges=exchanges(arm), passed_each=limits, passed_all=all(limits.values()))
    out['exact_ppl'] = {j: next(s for s in d['summary'] if s['condition'] == 'exact')['ppl'] for j, d in scores.items()}
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    d = p.parse_args().directory
    res = {}
    for tag, first in [('', 2001), ('_v2', 2101), ('_v3', 2201), ('_v4', 2301)]:
        if (d / f'elf_allblocks{tag}_qwen.json').exists():
            res[tag[1:] if tag else 'v1'] = evaluate(d, tag, list(range(first, first + 32)))
    (d / 'allblock_decision.json').write_text(json.dumps(res, indent=1) + '\n')
    for v, r in res.items():
        for arm, a in r['arms'].items():
            print(v, arm, {j: round(x['point'], 3) for j, x in a['ppl_ratio'].items()},
                  {j: round(x['ci95'][1], 3) for j, x in a['ppl_ratio'].items()}, 'H', round(a['entropy_change']['ci95'][0], 3),
                  'agree', round(a['agreement']['point'], 3), 'oor', a['out_of_range_total'], 'pass', a['passed_all'])
