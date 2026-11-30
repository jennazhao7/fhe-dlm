"""Build results/course_review/Project Report.docx from the measured records (python-docx)."""
import json
import re
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import os
d = Path(os.environ.get('RESULTS', 'results/course_review'))
J = lambda name: json.loads((d / name).read_text())
f = J('findings.json')
hw = f['hardware']
q = {(r['K'], r['condition']): r for r in f['quality']}
second = {(r['K'], r['condition']): r for r in J('elf_quality_qwen.json')['summary']}
hold = J('holdout_decision.json')
tr = {(r['K'], r['arm']): r['trace'] for r in f['trajectory']}
effects = {(r['K'], r['metric']): r for r in f['effects']}
ab = J('allblock_decision.json')
v1, v2 = ab['v1'], ab['v2']
fits1 = J('gate_fits.json')['rows']
fits2 = J('gate_fits_v2.json')['rows']
fits4 = J('gate_fits_v4.json')['rows']
diag1 = J('range_diagnostic.json')['results']
diag2 = J('range_diagnostic_v2.json')['results']
diag4 = J('range_diagnostic_v4.json')['results']
mdlm = J('ancillary_mdlm_encrypted_64.json')


def big(name):
    """Medians of the N=16384 benchmark (exact, cached, poly)."""
    b = J(name)
    out = {'context_mib': b['public_context_bytes'] / 2**20, 'moduli': b['coeff_modulus_bits'], 'scale': b['scale_bits'], 'ring': b['degree']}
    for arm in ('exact', 'cached', 'poly'):
        rows = [r for r in b['records'] if r['arm'] == arm]
        if not rows:
            continue
        v = dict(server_s=[sum(s['server_s'] for s in r['stages']) for r in rows],
                 client_s=[r['client_s'] for r in rows],
                 mib=[sum(s['up'] + s['down'] for s in r['stages']) / 2**20 for r in rows],
                 up=[sum(s['up'] for s in r['stages']) / 2**20 for r in rows],
                 down=[sum(s['down'] for s in r['stages']) / 2**20 for r in rows],
                 ckks=[r['ckks_relative_error'] for r in rows], total=[r['total_relative_error'] for r in rows],
                 plain=[r['plain_relative_error'] for r in rows])
        out[arm] = {k: float(np.median(x)) for k, x in v.items()}
        out[arm]['range_server'] = (min(v['server_s']), max(v['server_s']))
        out[arm]['n'] = len(rows)
        out[arm]['visits'] = len(rows[0]['stages'])
    return out


P15 = big('elf_ckks_poly15.json')


def ci(v, n=2, m=1):
    x = v['point'] * m
    lo, hi = [t * m for t in v['ci95']]
    return f'{x:.{n}f} [{lo:.{n}f}, {hi:.{n}f}]'


def val(a, k):
    return hw[a][k]['median']


def pc_(x):
    return f'{100 * x:.2g}%'


def fitrow(rows, kind, deg):
    return {r['block']: r for r in rows if r['kind'] == kind and r['degree'] == deg}


lab = dict(exact='Client gate', cached='Cached branch', quadratic='Quadratic gate')
qlab = dict(exact='Exact', first='First round only', every='Every round')
armlab = dict(p15_all='Degree 15, rounds 1–32', p7_all='Degree 7, rounds 1–32', p7_late='Degree 7, rounds 25–32', p2_late='Degree 2, rounds 25–32',
              p15_late='Degree 15, rounds 25–32', p15_last16='Degree 15, rounds 17–32', s15_all='Degree 15, rounds 1–32, split',
              s15_late='Degree 15, rounds 25–32, split', s7_late='Degree 7, rounds 25–32, split')

# ---------------------------------------------------------------- document style
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(.9)
sec.top_margin, sec.bottom_margin = Inches(.8), Inches(.8)
sec.header_distance = sec.footer_distance = Inches(.35)
for sn in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Heading 3', 'Caption']:
    st = doc.styles[sn]
    st.font.name = 'Georgia' if sn in ['Normal', 'Title'] else 'Arial'
    st.font.color.rgb = RGBColor(27, 36, 48)
    st.font.size = Pt({'Normal': 10.5, 'Title': 22, 'Heading 1': 15, 'Heading 2': 11.5, 'Heading 3': 10.5, 'Caption': 8.8}[sn])
    st.font.bold = sn in ['Heading 1', 'Heading 2', 'Heading 3', 'Title']
    st.font.italic = False
    pf = st.paragraph_format
    pf.space_before = Pt({'Normal': 0, 'Title': 0, 'Heading 1': 12, 'Heading 2': 8, 'Heading 3': 6, 'Caption': 2}[sn])
    pf.space_after = Pt(5 if sn in ['Normal', 'Caption'] else 4)
    pf.line_spacing = 1.12
    if sn.startswith('Heading'):
        pf.keep_with_next = True
for loc, txt in [(sec.header, 'JENNA ZHAO  /  UNIVERSITY OF NOTRE DAME  /  COURSE PROJECT REPORT'),
                 (sec.footer, 'CLIENT ASSISTANCE FOR ENCRYPTED DIFFUSION LANGUAGE MODELS  /  ')]:
    run = loc.paragraphs[0].add_run(txt)
    run.font.name, run.font.size, run.font.color.rgb = 'Arial', Pt(7.5), RGBColor(90, 101, 115)
fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE'); sec.footer.paragraphs[0]._p.append(fld)


def p(s, style=None):
    return doc.add_paragraph(s, style)


def h(s):
    return doc.add_heading(s, 1)


def h2(s):
    return doc.add_heading(s, 2)


def cap(s):
    c = doc.add_paragraph(s, 'Caption')
    return c


def bullets(items):
    for it in items:
        para = doc.add_paragraph(style='List Bullet')
        if isinstance(it, tuple):
            r = para.add_run(it[0]); r.bold = True
            para.add_run(it[1])
        else:
            para.add_run(it)
        para.paragraph_format.space_after = Pt(3)


def tab(head, body, widths, size=8.8):
    t = doc.add_table(rows=0, cols=len(head)); t.autofit = False
    for col, w in zip(t.columns, widths):
        col.width = Inches(w)
    for i, row in enumerate([head] + body):
        cells = t.add_row().cells
        for cell, txt, w in zip(cells, row, widths):
            cell.width = Inches(w)
            pr = cell._tc.get_or_add_tcPr()
            shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), '1B2430' if i == 0 else ('F5F3EE' if i % 2 == 0 else 'FFFFFF')); pr.append(shd)
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = para.paragraph_format.space_before = Pt(2.5)
            para.paragraph_format.line_spacing = 1.0
            if i < len(body):
                para.paragraph_format.keep_with_next = True
            run = para.add_run(str(txt)); run.font.name = 'Arial'; run.font.size = Pt(size); run.bold = i == 0
            if i == 0:
                run.font.color.rgb = RGBColor(255, 255, 255)
    # keep header row with the table on page breaks
    trpr = t.rows[0]._tr.get_or_add_trPr(); hdr = OxmlElement('w:tblHeader'); trpr.append(hdr)
    for row in t.rows:
        cant = OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(cant)
    borders = OxmlElement('w:tblBorders')
    for side in ['top', 'bottom', 'left', 'right', 'insideH', 'insideV']:
        el = OxmlElement('w:' + side); el.set(qn('w:val'), 'single'); el.set(qn('w:sz'), '3'); el.set(qn('w:color'), 'D4D9DE'); borders.append(el)
    t._tbl.tblPr.append(borders)
    return t


def fig(path, width=6.4):
    para = doc.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_after = Pt(0); para.paragraph_format.keep_with_next = True
    para.add_run().add_picture(str(path), width=Inches(width))


# ---------------------------------------------------------------- derived numbers
quad_mib, exact_mib, cached_mib = val('quadratic', 'mib'), val('exact', 'mib'), val('cached', 'mib')
A1 = v1['arms']; A2 = v2['arms']
VERS = [v for v in ('v1', 'v2', 'v3', 'v4') if v in ab]
VDESC = {'v1': 'every 16th position', 'v2': 'adds the 12 conditioning positions', 'v3': 'as version 2; late degree-15 schedules',
         'v4': 'client evaluates the 12 conditioning positions; fit on content positions'}
VSEEDS = {v: f"{ab[v]['seeds'][0]}–{ab[v]['seeds'][1]}" for v in VERS}
ALL = [(v, a, ab[v]['arms'][a]) for v in VERS for a in ab[v]['arms']]
passing = [(v, a, x) for v, a, x in ALL if x['passed_all']]
armtext = lambda arm: armlab[arm].replace(', split', '').lower()
deg = lambda arm: int(re.search(r'(\d+)', arm).group(1))
best = min(passing, key=lambda t: (t[2]['exchanges'], deg(t[1]))) if passing else None
ex_exact = v1['exchanges_exact']
w2 = {k: fitrow(fits2, *k) for k in [('wlsr', 15), ('wlsr', 7), ('wlsr', 2), ('cheb', 15), ('quad_fixed', 2)]}
rng = lambda rows: (min(r['gate_err'] for r in rows.values()), max(r['gate_err'] for r in rows.values()))
q15lo, q15hi = rng(w2[('wlsr', 15)]); c15lo, c15hi = rng(w2[('cheb', 15)])
quad_bad = [b + 1 for b, r in w2[('quad_fixed', 2)].items() if r['gate_err'] > 1]
pr = P15['poly']; pe = P15['exact']; pc = P15['cached']


def judge_pair(a):
    return a['ppl_ratio']['gpt'], a['ppl_ratio']['qwen']


# ---------------------------------------------------------------- all-block narrative
A3 = ab['v3']['arms'] if 'v3' in ab else None
A4 = ab['v4']['arms'] if 'v4' in ab else None
tot_inputs = A1['p15_all']['gate_inputs_total']
b_grew = [b + 1 for b in range(12) if fitrow(fits2, 'wlsr', 15)[b]['B'] > fitrow(fits1, 'wlsr', 15)[b]['B'] + 1e-9]
late_agree = sorted(x['agreement']['point'] for v, a, x in ALL if 'late' in a and not a.startswith(('p2', 's2')))
q_first = second[32, 'first']['ppl_ratio']
ALLBLOCK_INTRO = (f"Section 4.5 changed one of twelve gates and saved 8 of 128 block-1 exchanges. A deployed server would replace the gate in every block. I ran four tests on the full model, each written down before its texts were generated, each on 32 new paired seeds, and each judged by the rule of Section 4.5. "
                  "Versions 1 and 2 compare four polynomial schedules with exact ELF-B. Version 3 adds two late degree-15 schedules and was frozen before any version-2 text was scored. Version 4 was designed after version 2 was scored. Table 6 lists every arm.")
ALLBLOCK_DISCUSSION = [
    f"Version 1 diverged. Its calibration sampled only position 0 of the 12 conditioning positions (0–11), whose gate inputs exceed the fitted interval from the first round (Section 4.6). Each every-round arm saw about {A1['p15_all']['out_of_range_total'] / 1000:.0f} thousand out-of-range gate inputs, in all 32 runs. With degree 15 in every round, token agreement fell to {100 * A1['p15_all']['agreement']['point']:.0f}% and perplexity rose by {100 * (A1['p15_all']['ppl_ratio']['gpt']['point'] - 1):.0f}% (GPT-2) and {100 * (A1['p15_all']['ppl_ratio']['qwen']['point'] - 1):.0f}% (Qwen).",
    f"Version 2 covered the conditioning positions. Out-of-range inputs fell to {A2['p15_all']['out_of_range_total']} for degree 15 in every round, about one in 10⁸ of the {tot_inputs / 1e9:.0f} billion gate inputs, but no arm passed. Degree 7 in every round lowered perplexity by degenerating: entropy fell by {-A2['p7_all']['entropy_change']['point']:.2f} nats and repeated four-grams rose to {100 * A2['p7_all']['rep4']['point']:.0f}% from about 6%. That failure mode is why the rule checks entropy. Degree 15 in every round came closest ({A2['p15_all']['ppl_ratio']['gpt']['point']:.2f} and {A2['p15_all']['ppl_ratio']['qwen']['point']:.2f}). Covering the conditioning tokens widened the interval in {len(b_grew)} blocks, which cost accuracy on content positions: degree 7 in rounds 25–32 went from a GPT-2 ratio of {A1['p7_late']['ppl_ratio']['gpt']['point']:.2f} in version 1 to {A2['p7_late']['ppl_ratio']['gpt']['point']:.2f}.",
]
if A3:
    ALLBLOCK_DISCUSSION.append(
        f"Version 3 applied degree 15 in all blocks only late. In rounds 25–32 it {'passed' if A3['p15_late']['passed_all'] else 'failed'}: GPT-2 {ci(A3['p15_late']['ppl_ratio']['gpt'], 3)}, Qwen {ci(A3['p15_late']['ppl_ratio']['qwen'], 3)}, entropy change {ci(A3['p15_late']['entropy_change'], 3)} nats, with {100 * A3['p15_late']['agreement']['point']:.0f}% of tokens matching and final latent error {ci(A3['p15_late']['state_error'])}. "
        f"Starting at round 17 {'passed' if A3['p15_last16']['passed_all'] else 'failed'} ({A3['p15_last16']['ppl_ratio']['gpt']['point']:.2f} and {A3['p15_last16']['ppl_ratio']['qwen']['point']:.2f}). The late schedule saves {ex_exact - A3['p15_late']['exchanges']} of {ex_exact:,} exchanges per generation ({100 * (1 - A3['p15_late']['exchanges'] / ex_exact):.0f}%).")
if A4:
    s4 = A4['s15_all']
    ALLBLOCK_DISCUSSION.append(
        "Version 4 resolves the trade-off between range and accuracy with a position split. The client already decrypts every position for normalization and attention, so it can evaluate the exact feed-forward layer for the 12 conditioning positions (1.2% of the feed-forward work) without an extra exchange, and the server polynomial can be fitted to content positions only. "
        f"With degree 15 in every round this {'passed' if s4['passed_all'] else 'failed'} (GPT-2 {ci(s4['ppl_ratio']['gpt'], 3)}, Qwen {ci(s4['ppl_ratio']['qwen'], 3)}, entropy change {ci(s4['entropy_change'], 3)}; {100 * s4['agreement']['point']:.0f}% of tokens matching). "
        f"The tighter content-only interval let some inputs escape: on the fit-check trajectory {diag4['exact_states']['total_out']} content-position inputs exceeded it, up to {diag4['exact_states']['max_ratio']:.2f} times the bound, and the arms saw {A4['s15_late']['out_of_range_total']:,} to {max(x['out_of_range_total'] for x in A4.values()):,} out-of-range inputs over 32 runs. "
        f"Degree 15 in rounds 25–32 {'passed' if A4['s15_late']['passed_all'] else 'failed'} ({A4['s15_late']['ppl_ratio']['gpt']['point']:.3f} and {A4['s15_late']['ppl_ratio']['qwen']['point']:.3f}), and degree 7 in rounds 25–32 {'passed' if A4['s7_late']['passed_all'] else 'failed'} ({A4['s7_late']['ppl_ratio']['gpt']['point']:.3f} and {A4['s7_late']['ppl_ratio']['qwen']['point']:.3f}), where the same degree-7 schedule had failed in versions 1 and 2.")
every_err = [x['state_error']['point'] for v, a, x in ALL if a.endswith('_all')]
ALLBLOCK_DISCUSSION.append(
    f"Across the four versions the pattern of Section 4.3 repeats at full scale. Every arm that used a polynomial in all 32 rounds ended with final latent error between {min(every_err):.2f} and {max(every_err):.2f}, even with gate errors of a few percent. The late schedules of degree 7 or 15 kept {100 * late_agree[0]:.0f}–{100 * late_agree[-1]:.0f}% of tokens; degree 2 kept far fewer. "
    + (f"The passing schedules were: {'; '.join(f'{armlab[a].lower()} (version {v[1]})' for v, a, x in passing)}. All three need {best[2]['exchanges']:,} instead of {ex_exact:,} exchanges per generation, {100 * (1 - best[2]['exchanges'] / ex_exact):.0f}% fewer; the degree-7 schedule uses one multiplicative level less, although its encrypted cost was not measured separately." if passing else "No all-block schedule passed."))

# ---------------------------------------------------------------- title + abstract
doc.add_paragraph('Client assistance for encrypted diffusion language models', 'Title')
p('Jenna Zhao  ·  University of Notre Dame  ·  November 30, 2026')
h2('Abstract')
if best:
    n_every = sum(1 for v, a, x in ALL if a.endswith('_all'))
    allblock_abs = (f"Extending the server gate to all 12 blocks required per-block polynomial fits and care with the model’s 12 conditioning tokens, whose rare large activations made a degree-15 polynomial diverge in the first of four prespecified tests. Across those tests, all {n_every} schedules that used the polynomial in every round failed, and {len(passing)} schedules restricted to the last eight rounds passed, lowering the client exchanges per generation from {ex_exact:,} to {best[2]['exchanges']:,}. The shallowest passing gate (degree 7) passed only when the client also evaluated the conditioning positions, which it already decrypts.")
else:
    allblock_abs = ("Extending the server gate to all 12 blocks failed in four prespecified tests on fresh seeds, although per-block fits reached a few percent function error.")
p("A server can apply a language model’s public weights to an encrypted prompt using the CKKS homomorphic encryption scheme. Nonlinear functions remain expensive. Each must either be approximated by a polynomial on the server or returned to the client, which holds the secret key, at the cost of one exchange (a request and reply). Diffusion language models repeat a full-sequence denoising pass many times, so an approximation error can feed into every later pass. I study this trade-off in Embedded Language Flows (ELF-B, 105M parameters), focusing on the SwiGLU feed-forward gate. "
  f"On a trained ELF-B block evaluated under CKKS by a separate server process, a server-side quadratic gate removed one of four client exchanges and cut traffic by {100 * (1 - quad_mib / exact_mib):.0f}% ({exact_mib:.2f} to {quad_mib:.2f} MiB for four positions). A degree-15 gate kept three exchanges and cut the block-output error from {100 * val('quadratic', 'plain_relative_error'):.1f}% to {100 * pr['plain']:.1f}%, but needed seven multiplicative levels and 4× larger ciphertexts. "
  f"In full 1,024-position plaintext generation with paired noise, changing the gate once, in the first of 32 rounds, raised the latent error from {100 * tr[32, 'first'][0]['point']:.2f}% after that round to {100 * q[32, 'first']['relative_final_rms']['point']:.0f}% at the end. Neither judge model found the resulting text less predictable. Restricting the block-1 quadratic to the last eight rounds passed a prespecified quality test on fresh seeds, with perplexity {100 * (hold['ppl_ratios']['gpt']['point'] - 1):.1f}% higher than exact. "
  + allblock_abs)

# ---------------------------------------------------------------- 1 introduction
h('1  Introduction')
p('A hosted language model reads every prompt it receives. Someone drafting a medical, legal or personal message may not want the provider to see it. Homomorphic encryption (HE) offers a way out: the client encrypts its input, the server computes on the ciphertexts, and only the client can decrypt the result [1]. The approximate scheme CKKS supports addition and multiplication of encrypted real vectors. Matrix products with public weights are therefore natural. Normalization, softmax and activation functions are not. Each nonlinearity must either be replaced by a polynomial that the server can evaluate, at a cost in multiplicative depth and accuracy, or be sent back to the client, which decrypts, computes the exact function, re-encrypts and replies. That second option costs an exchange, one round trip of ciphertexts, plus client work, and it reveals nothing to the server.')
p('Diffusion language models (DLMs) make this choice harder. An autoregressive model runs one forward pass per token. A DLM instead runs a full-sequence denoising pass K times and carries a continuous state from one pass to the next. An approximation that is harmless in one pass is applied K times, and each pass reads the state the previous pass wrote. My proposal asked two questions. What is the minimum client assistance that still yields useful generation while the server sees only ciphertexts? Does an approximation error that is tolerable in one pass compound across the K rounds?')
p('I answer both questions for one nonlinearity, the SwiGLU gate in every feed-forward layer of ELF-B [4]. ELF is a continuous DLM: it evolves token embeddings and decodes them only at the end, so no discrete decision forces the client into the loop between rounds. The contributions are as follows.')
bullets([
    ('A working encrypted ELF-B block with four gate placements. ', f'Client and server run in separate processes, and the server holds no secret key. The client-gate design is the proposal’s naive baseline, in which the client computes every nonlinear step. A server-side quadratic reduced exchanges from 4 to 3 and traffic by {100 * (1 - quad_mib / exact_mib):.0f}%. A degree-15 server gate also ran under encryption: it needs seven levels and cuts the block-output error to {100 * pr["plain"]:.1f}%.'),
    ('Evidence that gate errors compound across rounds. ', f'Paired-noise generation shows that a single first-round change grows to {100 * q[32, "first"]["relative_final_rms"]["point"]:.0f}% final latent error, yet neither judge found the text less predictable. Fidelity to one sampled output and text quality are different targets.'),
    ('When in the trajectory the client can step back. ', f'The same block-1 quadratic applied in every round kept {100 * q[32, "every"]["agreement"]["point"]:.0f}% of reference tokens. Applied only in rounds 25–32, it kept {100 * hold["agreement"]["point"]:.0f}% and passed a two-judge test fixed before the data were generated.'),
    ('How to fit server-side gates for a whole model. ', f'One quadratic does not transfer across blocks: its error exceeds 100% in blocks {", ".join(map(str, quad_bad))}. Uniform Chebyshev interpolation wastes accuracy on heavy-tailed inputs. A b²-weighted Chebyshev-basis fit with a small domain penalty reaches {100 * q15lo:.1f}–{100 * q15hi:.1f}% error at degree 15. The fitted interval must account for the 12 conditioning tokens, by covering them or by leaving them to the client; ignoring them made a prespecified all-block run diverge.'),
    ('Four prespecified all-block tests. ', (f'{len(passing)} of {len(ALL)} schedules passed, all restricted to rounds 25–32; they need {best[2]["exchanges"]:,} instead of {ex_exact:,} exchanges per generation. Every schedule that used the polynomial in all 32 rounds failed. A position split, in which the client evaluates the 12 conditioning positions it already decrypts, made a degree-7 late gate pass where it had failed twice.' if best else 'No all-block schedule passed; the report gives the bounds for every arm.')),
])

# ---------------------------------------------------------------- 2 related work
h('2  Related Work')
p('Private transformer inference. THE-X replaces transformer nonlinearities with HE-friendly approximations and evaluates them under encryption [9]. Iron [3], BOLT [11] and BumbleBee [12] combine HE for linear layers with interactive two-party protocols for nonlinear ones, protecting both the input and the weights. NEXUS evaluates a whole transformer non-interactively with polynomial approximations [13]. PUMA runs LLaMA-scale models with secure multiparty computation [14]. These systems target one forward pass for classification or autoregressive decoding. They do not ask how approximation error behaves when the same network is applied repeatedly to its own output. My setting is narrower (public weights, a semi-honest server, client-side attention), but it isolates that question.')
p('Polynomial approximation in CKKS. Evaluating a polynomial in the Chebyshev basis with baby-step giant-step scheduling is standard in CKKS bootstrapping and activation evaluation [15]. Its accuracy depends on knowing the input interval: outside it, a high-degree polynomial grows quickly. Large language models contain a few activations far larger than the rest [16]. In ELF these occur at the learned conditioning tokens. My gate fits weight the error by the gated product and include those positions during calibration.')
p('Diffusion language models. Diffusion-LM [17] and ELF [4] denoise continuous embeddings. MDLM [5] and LLaDA [18] denoise discrete masked tokens and commit tokens during sampling, which would force a client step every round under encryption. Song et al. study secure inference for image diffusion models and correct approximation error with an unconditional score [10]. I instead keep the trained weights fixed, change one gate at selected rounds and measure how its error carries into later states and into generated text.')

# ---------------------------------------------------------------- 3 method
h('3  Proposed Method')
h2('3.1  Model and threat model')
p('ELF-B has 12 transformer blocks with hidden width 768, 12 attention heads and a SwiGLU feed-forward layer [4, 6]. The input projection produces two 2,048-dimensional vectors a and b. The gate computes SiLU(a) · b, with SiLU(a) = a · sigmoid(a), and an output projection maps the result back to width 768. Twelve learned conditioning tokens (4 mode, 4 time, 4 guidance) precede the 1,024 content positions. I use the authors’ public OpenWebText checkpoint with exponential-moving-average weights.')
p('The client holds the CKKS secret key. A semi-honest server follows the protocol and holds the public weights, public evaluation keys and ciphertexts. It learns tensor sizes and the exchange schedule. In the experiments the server runs in a separately spawned process that never receives a secret-key object; decryption with its public context raises an error. Malicious servers, side channels and length hiding are out of scope.')
h2('3.2  Which operations cross the boundary')
p('In every design the server evaluates all learned dense projections of the block on ciphertexts. The client evaluates RMS normalization, rotary embeddings, attention scores, softmax, value aggregation and the residual additions after decryption. Client-side attention keeps the encrypted circuit small. It also means the experiments say nothing about encrypted attention cost. The designs differ only in where the feed-forward gate runs (Figure 1, Table 1).')
fig(d / 'protocol.png', 6.5)
cap('Figure 1. One ELF-B block under the client-gate design (top) and a server polynomial gate (bottom). Blue boxes run on the server on ciphertexts; each is one exchange. Dashed boxes run on the client after decryption.')
tab(['Design', 'Gate computation', 'Exchanges per block', 'Gate depth'], [
    ['Client gate (naive baseline)', 'Server returns a and b; client returns SiLU(a)·b', '4', '0'],
    ['Cached branch', 'Server keeps encrypted b and returns a; client returns SiLU(a); server multiplies', '4', '1'],
    ['Quadratic gate', 'Server evaluates (0.5a + c·a²)·b and the output projection', '3', '2'],
    ['Degree-d gate', 'Server evaluates p_d(a/B)·b and the output projection', '3', '⌈log₂(d + 1)⌉ + 1']],
    [1.6, 3.15, .95, 1.0])
cap('Table 1. An exchange is one batched client request and server reply. B is the fitted input bound of each block (Section 3.3). Two exchanges produce the attention projections in every design. Gate depth counts multiplicative levels for the gate alone. Each plaintext-weight product adds one more.')
h2('3.3  Polynomial gates')
p(f'The quadratic used in block 1 has a fixed linear term, 0.5a + c·a², because SiLU(a) ≈ a/2 near zero. I choose c to minimize the squared error of the gated product, Σ b²(SiLU(a) − 0.5a − c·a²)², which gives c = Σ a²b²(SiLU(a) − 0.5a) / Σ a⁴b² = {f["calibration"]:.4f} on gate samples from an eight-round calibration trajectory (seed 31873). Folding c and 1/c into the two public projections lets the server compute (ca)·(b/c)·(ca + 0.5) with one ciphertext multiplication fewer.')
p('For all 12 blocks I fit a separate polynomial per block on [−B, B], where B is 1.25 times the largest calibration value of |a| in that block, and compare three fits. Chebyshev interpolation approximates SiLU uniformly on the interval. Weighted least squares in the Chebyshev basis minimizes the error of SiLU(a)·b over the calibration samples, weighting each sample by b². The third fit adds a uniform grid on [−B, B] that carries 1% of the total weight, which keeps the polynomial bounded where samples are sparse. The weighting follows from what the next layer sees: an error in SiLU(a) matters in proportion to the b it multiplies. The domain penalty addresses the main hazard in CKKS: the server cannot clip, so any input beyond the fitted region is evaluated by the raw polynomial. Once coefficient products are counted, degree 2ᵏ − 1 is the largest degree that k levels can evaluate, so I test degrees 3, 7 and 15 (plus 2); a measured check confirmed that degree 15 takes four levels (Section 3.4).')
p('The per-block fits use a separate 32-round trajectory with the same seed (31873) and all 33 network calls including the decoder call. Which positions it samples matters, and Sections 4.6–4.7 compare three choices: every 16th position; every 16th position plus the 12 conditioning positions; and content positions only, with the client evaluating the conditioning positions exactly. A second trajectory (seed 31874) provides a held-out fit check.')
h2('3.4  Encrypted arithmetic')
p('I use TenSEAL [2] on Microsoft SEAL. Each content position is a separate packed vector. Biases are folded into an extra public input coordinate, since adding the bias to the logical output vector produced 4.6% error at the output projection and folding reduced it to 0.014%. The client re-encrypts at every exchange, so no design needs bootstrapping. The client, cached and quadratic designs use ring degree 8,192, scale 2³³ and moduli of 43, 33, 33, 33, 33 and 43 bits. A degree-15 gate needs a deeper chain: ring degree 16,384, scale 2³⁸ and moduli of 50, 8 × 38 and 50 bits. The server evaluates the polynomial in the power basis of a/B, with 1/B folded into the projection. A separate check found that the full server path (projection, polynomial, product with b, output projection) needs exactly seven levels. A six-level chain failed with a scale error. The benchmark therefore keeps one spare level.')
h2('3.5  Generation and paired comparisons')
p('All text-quality experiments generate 1,024 content positions with the full ELF-B in float32 using the authors’ stochastic sampler (self-conditioning guidance 3, external guidance 1, noise parameter γ = 1.5, logit-normal time grid). For each seed, the initial noise, time grid and every stochastic update are drawn once and replayed in every arm. I call each variant in a paired comparison an arm. Two arms that share a seed therefore differ only in the gate. The decoder call stays exact. Running the exact seed-811 generation twice reproduced all 1,024 token IDs at 8 and 32 rounds.')

# ---------------------------------------------------------------- 4 evaluation
h('4  Experimental Evaluation')
h2('4.1  Setup, data, baselines and metrics')
bullets([
    ('Data. ', 'ELF-B was trained on OpenWebText, and the public checkpoint carries that distribution. The proposal studies unconditional generation, so the evaluation set is generated text: 64 paired seeds per budget for the main comparison (811–874) and 32 fresh seeds for each of five prespecified tests (1901–1932, 2001–2032, 2101–2132, 2201–2232, 2301–2332). Encrypted block inputs come from three further seeds (901–903).'),
    ('Baselines. ', 'For cost, the client-gate design, in which the client computes every nonlinearity (the proposal’s naive baseline). For quality, exact ELF-B on the same seed, and the authors’ published 32-round reference (perplexity 24.1, entropy 5.15).'),
    ('Cost metrics. ', 'Client exchanges, ciphertext bytes in both directions, server and client time, multiplicative levels, and bootstraps (zero by construction).'),
    ('Quality metrics. ', 'Relative error of the latent state, token agreement with the paired exact output, and generative perplexity under GPT-2 Large [7] (as in ELF) and Qwen2.5-1.5B [8]. Perplexity pools token-level loss over sequences, up to each judge’s first 1,024 tokens. Unigram entropy and the fraction of repeated four-grams detect low-diversity text that a judge would score as predictable.'),
    ('Statistics. ', 'Intervals are 95% percentile intervals from 4,000 bootstrap resamples of whole paired seeds (random seed 291126).'),
    ('Hardware. ', 'Apple M5, 24 GB unified memory. Generation used the Metal backend; CKKS used four CPU threads. The encrypted runs were made with no other jobs running, except those reported in Table 2, which overlapped with generation.'),
])

h2('4.2  An encrypted ELF-B block')
p('I captured the first four content positions at the input to block 1 on three seeds (901–903), kept their rotary positions, and restricted attention to those four positions. Each seed ran every design in rotated order. Relative error is the Euclidean norm of the difference divided by the norm of the reference. I compare each decrypted output with the same circuit in floating point (encryption error) and with the original block (total error).')
tab(['Design', 'Exchanges', 'Payload MiB', 'Server s', 'Client s', 'Error vs same circuit', 'Error vs exact block'],
    [[lab[a], hw[a]['visits'], f"{val(a, 'mib'):.2f}", f"{val(a, 'server_s'):.0f}", f"{val(a, 'client_s'):.2f}", pc_(val(a, 'ckks_relative_error')), pc_(val(a, 'total_relative_error'))] for a in ('exact', 'cached', 'quadratic')],
    [1.35, .85, .85, .7, .7, 1.12, 1.12])
cap('Table 2. Ring degree 8,192. Medians over three inputs. Payload counts both directions (1 MiB = 2²⁰ bytes). Server time includes parsing, evaluation and serialization. These runs overlapped with plaintext generation, so their times are noisy (server ranges: ' + ', '.join(f"{lab[a].lower()} {hw[a]['server_s']['min']:.0f}–{hw[a]['server_s']['max']:.0f} s" for a in ('exact', 'cached', 'quadratic')) + ').')
p(f"Table 2 gives the results. The quadratic gate removed one exchange and {100 * (1 - quad_mib / exact_mib):.1f}% of the bytes. Caching the second branch kept the exact gate and four exchanges but saved {100 * (1 - cached_mib / exact_mib):.1f}% of the bytes. The public context with evaluation keys is {f['key_bytes'] / 2**20:.1f} MiB, sent once. Encryption added little error: {val('quadratic', 'ckks_relative_error'):.1e} for the quadratic circuit. The quadratic function itself, however, differs from the exact block by {100 * val('quadratic', 'plain_relative_error'):.1f}%.")
tab(['Design (ring 16,384)', 'Exchanges', 'Payload MiB', 'Upload / download MiB', 'Server s', 'Error vs same circuit', 'Error vs exact block'],
    [[n, P15[a]['visits'], f"{P15[a]['mib']:.2f}", f"{P15[a]['up']:.2f} / {P15[a]['down']:.2f}", f"{P15[a]['server_s']:.0f}", pc_(P15[a]['ckks']), pc_(P15[a]['total'])]
     for n, a in [('Client gate', 'exact'), ('Cached branch', 'cached'), ('Degree-15 gate', 'poly')]],
    [1.3, .85, .75, 1.0, .65, 1.05, 1.05])
cap(f"Table 3. Ring degree 16,384 with eight 38-bit levels, the parameters the degree-15 gate requires. Medians over three inputs (seeds 901–903), run with no other experiment on the machine. The public context is {P15['context_mib']:.0f} MiB.")
p(f"Table 3 repeats the comparison at the parameters the degree-15 gate needs. The degree-15 gate cut the block-output error from {100 * val('quadratic', 'plain_relative_error'):.1f}% to {100 * pr['plain']:.1f}% at the same three exchanges, and encryption added only {pr['ckks']:.1e} relative to the same circuit in floating point. With the larger ring, every ciphertext is bigger. Its payload of {pr['mib']:.2f} MiB is {100 * (1 - pr['mib'] / pe['mib']):.0f}% below the client gate at the same parameters, and its server time is {100 * (1 - pr['server_s'] / pe['server_s']):.0f}% lower, but the payload is {pr['mib'] / quad_mib:.1f} times the quadratic’s at ring degree 8,192 and the evaluation keys grow from {f['key_bytes'] / 2**20:.0f} to {P15['context_mib']:.0f} MiB. Higher degree buys accuracy with ciphertext size, not with exchanges.")

h2('4.3  Errors carry across denoising rounds')
p('Within each number of rounds and seed, the first-round arm applies the block-1 quadratic once and then restores the exact gate. The every-round arm applies it in all rounds. Figure 2 traces the latent error round by round.')
fig(d / 'elf_state_error.png', 6.2)
cap('Figure 2. Mean relative latent error after each round on 48 traced seeds (827–874), with paired 95% intervals. Logarithmic vertical axis. Traces use float16 storage. Final-state values in the text use float32 on all 64 seeds.')
p(f"At 32 rounds the first-round change produced {100 * tr[32, 'first'][0]['point']:.2f}% latent error after that round. With no further intervention the error grew to {ci(q[32, 'first']['relative_final_rms'])} at the final state, and {ci(q[32, 'first']['agreement'], 1, 100)}% of reference token positions survived. Applying the gate every round raised the final error to {ci(q[32, 'every']['relative_final_rms'])} and cut agreement to {ci(q[32, 'every']['agreement'], 1, 100)}%. Most of the growth happens in the last eight rounds, when the latent state commits to tokens. The answer to the second question is yes: an error that is small in one pass is amplified by later passes, even with no further approximation.")
p('Agreement measures fidelity to one sampled text, not quality. At seed 811 the exact 32-round output begins “This design is the one we saw earlier in our recent review.” With the every-round gate it begins “This song is popular among the viewer and viewers.” Both are fluent openings of different documents.')

h2('4.4  How the judges scored the generated text')
tab(['K', 'Block-1 gate', 'GPT-2 PPL', 'GPT-2 ratio [95% CI]', 'Qwen ratio [95% CI]', 'Entropy', 'Repeat-4'],
    [[k, qlab[a], f"{q[k, a]['ppl']['point']:.1f}", ci(q[k, a]['ppl_ratio'], 3), ci(second[k, a]['ppl_ratio'], 3), f"{q[k, a]['entropy']['point']:.2f}", f"{100 * q[k, a]['rep4']['point']:.1f}%"] for k in (8, 32) for a in ('exact', 'first', 'every')],
    [.45, 1.2, .75, 1.45, 1.45, .65, .75])
cap('Table 4. K is the number of denoising rounds; 64 paired texts per row. Ratios divide pooled perplexity (exponentiated mean token loss over all texts) by that of exact ELF-B at the same K, within one judge’s tokenizer. Entropy (nats) and Repeat-4, the fraction of repeated four-grams, use GPT-2 tokens.')
fig(d / 'elf_judge_ratios.png', 5.6)
cap('Figure 3. Perplexity ratio to exact ELF-B with paired 95% intervals for both judges.')
p(f"Table 4 and Figure 3 give the judge scores. At 32 rounds both judges estimated about 4% higher perplexity for the every-round gate, with intervals that include no change (GPT-2 {ci(q[32, 'every']['ppl_ratio'], 3)}, Qwen {ci(second[32, 'every']['ppl_ratio'], 3)}). Entropy moved by {ci(effects[32, 'entropy']['every_minus_exact'], 3)} nats. After a single first-round change, GPT-2 saw no change and Qwen a slightly lower perplexity ({ci(second[32, 'first']['ppl_ratio'], 3)}), so neither judge found the diverged text worse. At eight rounds both judges preferred the modified text: the gate made already noisy eight-round samples more predictable without reducing entropy. The exact arm reproduces the published reference: perplexity {ci(q[32, 'exact']['ppl'], 1)} against 24.1, and entropy {ci(q[32, 'exact']['entropy'])} against 5.15.")

h2('4.5  The client can skip the last eight gate visits in block 1')
p('Because most of the divergence arises late, I tested a schedule that keeps the exact gate in rounds 1–24 and uses the quadratic in rounds 25–32. The decision rule was written down before any of its 64 texts were generated: both judges’ upper 95% bounds on the perplexity ratio at most 1.10, and the lower bound on the entropy change at least −0.10 nats.')
tab(['Measure (32 fresh seeds)', 'Paired estimate [95% CI]', 'Requirement', 'Outcome'], [
    ['GPT-2 Large PPL ratio', ci(hold['ppl_ratios']['gpt'], 4), 'upper ≤ 1.10', 'pass' if hold['passed_each']['gpt'] else 'fail'],
    ['Qwen2.5-1.5B PPL ratio', ci(hold['ppl_ratios']['qwen'], 4), 'upper ≤ 1.10', 'pass' if hold['passed_each']['qwen'] else 'fail'],
    ['Entropy change (nats)', ci(hold['entropy_change'], 3), 'lower ≥ −0.10', 'pass' if hold['passed_each']['entropy'] else 'fail'],
    ['Token agreement', ci(hold['agreement'], 1, 100) + '%', '—', '—'],
    ['Final latent error', ci(hold['state_error']), '—', '—']], [1.85, 2.0, 1.3, .9])
cap('Table 5. Late-only block-1 quadratic against exact ELF-B on seeds 1901–1932.')
p(f"Table 5 shows that the schedule passed. GPT-2 Large detected a small increase, {100 * (hold['ppl_ratios']['gpt']['point'] - 1):.1f}%, well inside the 10% allowance, and {100 * hold['agreement']['point']:.1f}% of tokens matched. Applied to block 1 alone, though, it saves only 8 of the 128 block-1 exchanges during denoising. Larger savings require changing all twelve blocks.")

h2('4.6  Fitting a server gate for every block')
fig(d / 'gate_fits.png', 6.2)
cap('Figure 4. Held-out gate error, the norm of (p(a) − SiLU(a))·b divided by the norm of SiLU(a)·b, on seed 31874 for each block, with calibration on seed 31873 including the conditioning positions. Logarithmic scale.')
p(f"Figure 4 compares the fits. Reusing the block-1 quadratic in other blocks fails: its error exceeds 100% in blocks {', '.join(map(str, quad_bad))}, where the inputs have much wider ranges (B reaches {max(r['B'] for r in w2[('wlsr', 15)].values()):.0f} in block 12, against {w2[('wlsr', 15)][0]['B']:.1f} in block 1). Uniform Chebyshev interpolation at degree 15 gives {100 * c15lo:.0f}–{100 * c15hi:.0f}% error, because it spends accuracy evenly over an interval that the inputs rarely fill. The weighted fit with the domain penalty gives {100 * rng(w2[('wlsr', 2)])[0]:.0f}–{100 * rng(w2[('wlsr', 2)])[1]:.0f}% at degree 2, {100 * rng(w2[('wlsr', 7)])[0]:.0f}–{100 * rng(w2[('wlsr', 7)])[1]:.0f}% at degree 7 and {100 * q15lo:.1f}–{100 * q15hi:.1f}% at degree 15. With this calibration the unpenalized fit happens to be stable, but under the other two calibrations of Section 4.7 it was not: its held-out degree-15 error reached {fitrow(fits1, 'wls', 15)[8]['gate_err']:.0f}× in block 9 with the first calibration and {fitrow(fits4, 'wls', 15)[9]['gate_err']:.0f}× in block 10 with the content-only calibration, while the penalized fit stayed below {100 * max(max(r['gate_err'] for r in fitrow(f_, 'wlsr', 15).values()) for f_ in (fits1, fits4)):.0f}%.")
first1 = diag1['exact_states']['first_exceedance']
p(f"The interval also has to cover every position the server evaluates. My first calibration sampled every 16th position and therefore saw only position 0 of the 12 conditioning positions (0–11). On the others the exact model’s own states exceeded the fitted interval from the first round, reaching {diag1['exact_states']['max_ratio']:.2f} times the bound B. Out-of-range inputs concentrated at positions {', '.join(str(p_[0]) for p_ in diag1['exact_states']['top_positions'][:5])}. A degree-15 polynomial evaluated at 1.5 B is larger than SiLU by orders of magnitude. Adding positions 0–11 to the calibration widened B in {len(b_grew)} blocks. On a full trajectory of the fit-check seed, it left {diag2['exact_states']['total_out']} out-of-range input on exact states and {diag2['p_all']['total_out']} with the degree-15 gate in every block, all within {diag2['p_all']['max_ratio']:.3f} B.")

h2('4.7  Replacing the gate in all twelve blocks')
p(ALLBLOCK_INTRO)
rows = []
for v in VERS:
    for arm, a in ab[v]['arms'].items():
        g, w = judge_pair(a)
        rows.append([v[1], armlab[arm], f"{a['exchanges']:,}", ci(g, 2), ci(w, 2), ci(a['entropy_change'], 2), f"{100 * a['agreement']['point']:.0f}%", 'pass' if a['passed_all'] else 'fail'])
tab(['Test', 'Server gate in all 12 blocks', 'Exch.', 'GPT-2 ratio [95% CI]', 'Qwen ratio [95% CI]', 'Entropy change', 'Token match', 'Rule'], rows,
    [.42, 1.5, .62, 1.02, 1.02, 1.06, .5, .42], size=7.6)
cap(f"Table 6. Four prespecified all-block tests (versions 1–4), each on 32 fresh paired seeds against exact ELF-B. Exch. is client exchanges per generation. Calibration: version 1, every 16th position (seeds {VSEEDS['v1']}); version 2, adds the 12 conditioning positions (seeds {VSEEDS['v2']}); "
    + (f"version 3, version-2 fits with late degree-15 schedules (seeds {VSEEDS['v3']}); " if 'v3' in ab else '')
    + (f"version 4, the client evaluates the 12 conditioning positions exactly and the fit uses content positions only (“split”, seeds {VSEEDS['v4']}). " if 'v4' in ab else '')
    + f"Exact ELF-B needs {ex_exact:,} exchanges per generation (4 per block, 12 blocks, 32 rounds and the exact decoder call); counts follow from the measured per-block protocols. Rule: both upper bounds ≤ 1.10 and entropy lower bound ≥ −0.10 nats.")
for para in ALLBLOCK_DISCUSSION:
    p(para)

h2('4.8  Stretch goal: full encrypted generation with a masked-diffusion student')
p(f"The proposal listed full encrypted generation with a cut-down model and short outputs as a stretch goal. I reached it for a different DLM, a masked-diffusion student distilled from MDLM [5], using the public checkpoint trained on OpenWebText (about 110M parameters, 12 layers). The student replaces softmax with squared attention scores, (q·k/8 + b)²/z, and keeps standard LayerNorm. It ran with the OpenFHE library on four 24 GB GPUs through FIDESlib, a GPU backend for OpenFHE. The client encrypts the tokens and decrypts the logits. The server runs the embedding, every matrix product, LayerNorm through an encrypted reciprocal square root, attention, GELU as one Chebyshev series fitted over the calibrated input range, and the bootstraps, with no client step inside a pass. A {mdlm['steps']}-pass, {mdlm['L']}-position, 50%-infill generation took {mdlm['s_per_pass']:.0f} s per pass. Every committed token matched the plaintext student, and per pass at least {100 * mdlm['argmax_agree_min']:.1f}% of positions had the same most likely token; the maximum logit error was {mdlm['logit_max_abs_err']:.3f} and the maximum KL divergence to plaintext {mdlm['kl_to_plain_max']:.1e}. The student recovered {round(mdlm['sample']['infill_matches_original'] * mdlm['sample']['n_masked'])} of {mdlm['sample']['n_masked']} masked tokens of the source passage, a measure of the small student’s quality rather than of encryption. A masked DLM commits tokens between passes, so the client necessarily acts between rounds. An earlier attempt to replace GELU with a trained low-degree polynomial failed because about 2% of its inputs fell outside the fitted range, the same failure mode as Section 4.6. This run shows the full encrypted pass is feasible; it does not answer the ELF question.")

# ---------------------------------------------------------------- 5 conclusion
h('5  Conclusion and Future Work')
p(f"Question 1, the minimum client assistance: for one ELF-B block the client can drop from four exchanges to three by letting the server evaluate the gate. A quadratic does this at gate depth 2 with {100 * val('quadratic', 'plain_relative_error'):.0f}% block-output error. A degree-15 polynomial does it at gate depth 5 with {100 * pr['plain']:.1f}% error, but needs a larger ring and 4× larger ciphertexts. In generation, the block-1 quadratic is acceptable when restricted to the last eight rounds. "
  + (f"Across all twelve blocks, a server gate in rounds 25–32 passed the same test in {len(passing)} designs, including a degree-7 gate when the client evaluates the conditioning positions, so the client can skip {ex_exact - best[2]['exchanges']} of {ex_exact:,} exchanges per generation under the tested proxies. Every design that used a polynomial in all 32 rounds failed. Two things decided the outcome: when in the trajectory the polynomial ran, and whether its interval matched the rare large inputs it would meet." if best else "Across all twelve blocks no tested schedule passed, so the measured minimum for the whole model remains the late block-1 schedule.")
  + " Question 2, compounding: yes. A gate change in one early round grows into a different sample by the last round, so the error tolerated in a single pass is not the right budget. Fidelity and quality diverge, though: neither judge found the diverged samples less predictable. Table 7 maps the results to the proposal.")
tab(['Proposal item', 'Status', 'Where'], [
    ['Working encrypted ELF block, cheapest setup that keeps text good', 'Done: four gate designs under CKKS, separate server process', '§4.2, Tables 2–3'],
    ['Compare against the client computing every nonlinear step', 'Done: client-gate baseline at both parameter sets', 'Tables 2–3'],
    ['Chebyshev approximation of nonlinearities', 'Done for SiLU; weighted Chebyshev-basis fits outperform interpolation', '§4.6, Figure 4'],
    ['Plaintext simulation of full ELF-B, GPT-2 Large perplexity', 'Done: 64 + 5 × 32 paired seeds, 1,024 tokens', '§4.3–4.7'],
    ['Second judge, 1–2B model', 'Done: Qwen2.5-1.5B', 'Tables 4–6'],
    ['FHE cost: depth, bootstraps; server latency; client round trips, bytes, compute', 'Done for one block; full-model exchanges projected', 'Tables 1–3, 6'],
    ['Stretch: full encrypted generation, cut-down model, short outputs', 'Done for a masked-DLM student (64 positions); not for ELF', '§4.8'],
    ['Stretch: encryption-friendly RMSNorm; distillation to fewer rounds', 'Not attempted for ELF', '—']], [2.6, 2.65, 1.2], size=8.3)
cap('Table 7. Proposal items and their status.')

p('Limitations. All quality numbers come from plaintext simulation of the approximations; only single blocks ran encrypted, on four positions with client-side attention, so the full-model exchange and byte counts are projections. The quality test uses unconditional samples and two automatic judges. It does not measure prompt relevance or human preference. Each fit uses one calibration trajectory, and the domain-penalty weight was chosen after looking at the fit-check seed. Version 2 of the all-block test followed the diagnosis of version 1, and version 4 was designed after version 2 was scored; every version used fresh seeds and a rule fixed in advance. The encrypted block inputs come from the first round, where activations are smallest.')
p('Next steps. (1) Evaluate the selected schedule on private-prefix continuation, scoring relevance as well as fluency, with blinded human preferences. (2) Give each block and round its own error budget: rounds 17–32 failed and rounds 25–32 passed, so the boundary lies between them, and every-round replacement may need retraining rather than a better fit. (3) Move attention to the server, pack many positions per ciphertext, and measure an encrypted multi-block pass on GPU at 64 and 256 positions; this would turn the projected exchange and byte savings into measured latency. (4) Treat range safety as part of the design: the out-of-range inputs that broke the first all-block run, and the trained polynomial GELU that failed for the masked student (Section 4.8), both come from rare large activations. Training with a range penalty, or a cheap client-side range check, could make higher-degree gates usable in more rounds. (5) A new question these results raise: since judges accept diverged samples, can an encrypted DLM aim for distributional rather than sample-level fidelity, and how would a client verify that?')
h2('Data and code')
p('Reproduction.zip contains the scripts, the five frozen protocols (HOLDOUT.md and HOLDOUT_ALLBLOCKS.md through HOLDOUT_ALLBLOCKS_V4.md), pinned model revisions, all generated texts, per-text judge scores, gate fits, range diagnostics, ciphertext byte counts and stage times, and the source data for every figure and table.')

# ---------------------------------------------------------------- references
# Renumber citations in order of first use.
import re as _re
_order = []
def _paras():
    for para in doc.paragraphs:
        yield para
for para in _paras():
    for m in _re.finditer(r'\[(\d+(?:, \d+)*)\]', para.text):
        for n in m.group(1).split(', '):
            if int(n) not in _order:
                _order.append(int(n))
_map = {old: new + 1 for new, old in enumerate(_order)}
def _renum(text):
    return _re.sub(r'\[(\d+(?:, \d+)*)\]', lambda m: '[' + ', '.join(str(x) for x in sorted(_map[int(n)] for n in m.group(1).split(', '))) + ']', text)
for para in _paras():
    for run in para.runs:
        if '[' in run.text:
            run.text = _renum(run.text)
h('References')
refs = [
    ('[1] J. H. Cheon, A. Kim, M. Kim, and Y. Song. Homomorphic Encryption for Arithmetic of Approximate Numbers. ASIACRYPT, 2017.', 'https://eprint.iacr.org/2016/421'),
    ('[2] A. Benaissa, B. Retiat, B. Cebere, and A. E. Belfedhal. TenSEAL: A Library for Encrypted Tensor Operations Using Homomorphic Encryption. ICLR Workshop on Distributed and Private Machine Learning, 2021.', 'https://arxiv.org/abs/2104.03152'),
    ('[3] M. Hao, H. Li, H. Chen, P. Xing, G. Xu, and T. Zhang. Iron: Private Inference on Transformers. NeurIPS, 2022.', 'https://proceedings.neurips.cc/paper/2022/hash/64e2449d74f84e5b1a5c96ba7b3d308e-Abstract.html'),
    ('[4] K. Hu, L. Qiu, Y. Lu, H. Zhao, T. Li, Y. Kim, J. Andreas, and K. He. ELF: Embedded Language Flows. NeurIPS, 2026. arXiv:2605.10938.', 'https://arxiv.org/abs/2605.10938'),
    ('[5] S. S. Sahoo, M. Arriola, Y. Schiff, A. Gokaslan, E. Marroquin, J. T. Chiu, A. Rush, and V. Kuleshov. Simple and Effective Masked Diffusion Language Models. NeurIPS, 2024.', 'https://arxiv.org/abs/2406.07524'),
    ('[6] N. Shazeer. GLU Variants Improve Transformer. arXiv:2002.05202, 2020.', 'https://arxiv.org/abs/2002.05202'),
    ('[7] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever. Language Models are Unsupervised Multitask Learners. OpenAI technical report, 2019.', 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf'),
    ('[8] Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024.', 'https://arxiv.org/abs/2412.15115'),
    ('[9] T. Chen, H. Bao, S. Huang, L. Dong, B. Jiao, D. Jiang, H. Zhou, J. Li, and F. Wei. THE-X: Privacy-Preserving Transformer Inference with Homomorphic Encryption. Findings of ACL, 2022.', 'https://aclanthology.org/2022.findings-acl.277/'),
    ('[10] J. Song, G. Park, U. Kim, J. Park, and E. Yang. Secure Inference for Diffusion Models via Unconditional Scores. ICLR, 2026.', 'https://proceedings.iclr.cc/paper_files/paper/2026/hash/9f6c0fb150fc9de81d78d85b082f26f1-Abstract-Conference.html'),
    ('[11] Q. Pang, J. Zhu, H. Möllering, W. Zheng, and T. Schneider. BOLT: Privacy-Preserving, Accurate and Efficient Inference for Transformers. IEEE S&P, 2024.', 'https://eprint.iacr.org/2023/1893'),
    ('[12] W. Lu, Z. Huang, Z. Gu, J. Li, J. Liu, C. Hong, K. Ren, T. Wei, and W. Chen. BumbleBee: Secure Two-party Inference Framework for Large Transformers. NDSS, 2025.', 'https://eprint.iacr.org/2023/1678'),
    ('[13] J. Zhang, X. Yang, L. He, K. Chen, W. Lu, Y. Wang, X. Hou, J. Liu, K. Ren, and X. Yang. Secure Transformer Inference Made Non-interactive. NDSS, 2025.', 'https://eprint.iacr.org/2024/136'),
    ('[14] Y. Dong, W. Lu, Y. Zheng, H. Wu, D. Zhao, J. Tan, Z. Huang, C. Hong, T. Wei, and W. Chen. PUMA: Secure Inference of LLaMA-7B in Five Minutes. arXiv:2307.12533, 2023.', 'https://arxiv.org/abs/2307.12533'),
    ('[15] J.-P. Bossuat, C. Mouchet, J. Troncoso-Pastoriza, and J.-P. Hubaux. Efficient Bootstrapping for Approximate Homomorphic Encryption with Non-Sparse Keys. EUROCRYPT, 2021.', 'https://eprint.iacr.org/2020/1203'),
    ('[16] M. Sun, X. Chen, J. Z. Kolter, and Z. Liu. Massive Activations in Large Language Models. COLM, 2024.', 'https://arxiv.org/abs/2402.17762'),
    ('[17] X. L. Li, J. Thickstun, I. Gulrajani, P. Liang, and T. B. Hashimoto. Diffusion-LM Improves Controllable Text Generation. NeurIPS, 2022.', 'https://arxiv.org/abs/2205.14217'),
    ('[18] S. Nie, F. Zhu, Z. You, X. Zhang, J. Ou, J. Hu, J. Zhou, Y. Lin, J.-R. Wen, and C. Li. Large Language Diffusion Models. arXiv:2502.09992, 2025.', 'https://arxiv.org/abs/2502.09992'),
]


def link(paragraph, label, url):
    rel = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    obj = OxmlElement('w:hyperlink'); obj.set(qn('r:id'), rel)
    run = OxmlElement('w:r'); fmt = OxmlElement('w:rPr')
    col = OxmlElement('w:color'); col.set(qn('w:val'), '2C5F9E'); fmt.append(col)
    sz = OxmlElement('w:sz'); sz.set(qn('w:val'), '18'); fmt.append(sz); run.append(fmt)
    t = OxmlElement('w:t'); t.set(qn('xml:space'), 'preserve'); t.text = label; run.append(t); obj.append(run); paragraph._p.append(obj)


assert sorted(_map) == list(range(1, len(refs) + 1)), f'uncited or unknown references: {sorted(_map)}'
for i, (s, url) in sorted(enumerate(refs), key=lambda t: _map[t[0] + 1]):
    s = _re.sub(r'^\[\d+\]', f'[{_map[i + 1]}]', s)
    para = p(s); link(para, '  link', url)
    if i == 3:
        link(para, '  code', 'https://github.com/lillian039/ELF/tree/b29d8833609e9ab7f67cd9da39435ac5cea04837')
    para.paragraph_format.space_after = Pt(3); para.paragraph_format.line_spacing = 1.03
    for r in para.runs:
        r.font.size = Pt(9)
doc.core_properties.title = 'Client assistance for encrypted diffusion language models'
doc.core_properties.author = 'Jenna Zhao'
doc.save(d / 'Project Report.docx')
print('saved')
