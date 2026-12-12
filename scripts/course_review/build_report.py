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
    return f'{100 * x:.1f}%' if x >= .01 else f'{100 * x:.2g}%'


WORD = dict(enumerate('zero one two three four five six seven eight nine ten'.split()))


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
sec.left_margin = sec.right_margin = Inches(.82)
sec.top_margin, sec.bottom_margin = Inches(.76), Inches(.75)
sec.header_distance = sec.footer_distance = Inches(.35)
for sn in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Heading 3', 'Caption']:
    st = doc.styles[sn]
    st.font.name = 'Times New Roman'
    fonts = st.element.get_or_add_rPr().rFonts
    for attribute in list(fonts.attrib):
        if 'theme' in attribute.lower():
            del fonts.attrib[attribute]
    for key in ('ascii', 'hAnsi', 'eastAsia', 'cs'):
        fonts.set(qn('w:' + key), 'Times New Roman')
    st.font.color.rgb = RGBColor(20, 20, 20)
    st.font.size = Pt({'Normal': 11, 'Title': 22, 'Heading 1': 15, 'Heading 2': 11.5, 'Heading 3': 10.5, 'Caption': 9.5}[sn])
    st.font.bold = sn in ['Heading 1', 'Heading 2', 'Heading 3', 'Title']
    st.font.italic = False
    pf = st.paragraph_format
    pf.space_before = Pt({'Normal': 0, 'Title': 0, 'Heading 1': 12, 'Heading 2': 8, 'Heading 3': 6, 'Caption': 2}[sn])
    pf.space_after = Pt(4)
    pf.line_spacing = 1.06
    if sn.startswith('Heading'):
        pf.keep_with_next = True
# A short running title and a page number leave the text as the main focus.
header = sec.header.paragraphs[0]
header.add_run('Client assistance for encrypted diffusion language models').italic = True
header.runs[0].font.size = Pt(9)
footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
field = OxmlElement('w:fldSimple')
field.set(qn('w:instr'), 'PAGE')
footer._p.append(field)
for sn in ('Title', 'Subtitle'):
    pr = doc.styles[sn].element.get_or_add_pPr()
    for border in pr.findall(qn('w:pBdr')):
        pr.remove(border)
doc.styles['List Bullet'].font.name = 'Times New Roman'
doc.styles['List Bullet'].font.size = Pt(11)


def p(s, style=None):
    return doc.add_paragraph(s, style)


def h(s):
    return doc.add_heading(s, 1)


def h2(s):
    return doc.add_heading(s, 2)


CAPTION_TITLES = {
    'Figure 1': 'Client and server operations in one ELF-B block',
    'Figure 2': 'Propagation of a block-1 gate error across denoising rounds',
    'Figure 3': 'Polynomial gate error across the twelve ELF-B blocks',
    'Table 1': 'Gate placement, client exchanges and multiplicative depth',
    'Table 2': 'Communication, latency and error for one encrypted block',
    'Table 3': 'Estimated time per block visit on two assumed network links',
    'Table 4': 'Text quality after replacing the gate in block 1',
    'Table 5': 'Quality and client exchanges for the thirteen all-block schedules',
    'Table 6': 'Opening sentences generated from the same noise',
}


def cap(s):
    label, detail = s.split('. ', 1)
    is_table = label.startswith('Table')
    previous = doc.tables[-1] if is_table else None
    caption = doc.add_paragraph(style='Caption')
    caption.add_run(label + '. ').bold = True
    caption.add_run(CAPTION_TITLES[label] + '.').italic = True
    if is_table:
        previous._tbl.addprevious(caption._p)
        caption.paragraph_format.keep_with_next = True
        doc.add_paragraph(detail, 'Caption')
    else:
        caption.add_run(' ' + detail)
    return caption


def bullets(items):
    for it in items:
        para = doc.add_paragraph(style='List Bullet')
        if isinstance(it, tuple):
            r = para.add_run(it[0]); r.bold = True
            para.add_run(it[1])
        else:
            para.add_run(it)
        para.paragraph_format.space_after = Pt(3)


def mostly_numeric(values):
    return sum(bool(re.match(r'^[+−–-]?[0-9]', str(v))) for v in values) > len(values) / 2


def tab(head, body, widths, size=8.8):
    t = doc.add_table(rows=0, cols=len(head)); t.autofit = False
    for col, w in zip(t.columns, widths):
        col.width = Inches(w)
    numeric_cols = [mostly_numeric(col) for col in zip(*body)]
    for i, row in enumerate([head] + body):
        cells = t.add_row().cells
        for j, (cell, txt, w) in enumerate(zip(cells, row, widths)):
            cell.width = Inches(w)
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = para.paragraph_format.space_before = Pt(2)
            para.paragraph_format.line_spacing = 1
            para.paragraph_format.keep_with_next = i < len(body)
            if numeric_cols[j]:
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = para.add_run(str(txt))
            run.font.name = 'Times New Roman'
            run.font.size = Pt(size + .3)
            run.bold = i == 0
            if i == 0:
                edges = OxmlElement('w:tcBorders')
                edge = OxmlElement('w:bottom')
                edge.set(qn('w:val'), 'single')
                edge.set(qn('w:sz'), '4')
                edge.set(qn('w:color'), '555555')
                edges.append(edge)
                cell._tc.get_or_add_tcPr().append(edges)
    # keep header row with the table on page breaks
    trpr = t.rows[0]._tr.get_or_add_trPr(); hdr = OxmlElement('w:tblHeader'); trpr.append(hdr)
    for row in t.rows:
        cant = OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(cant)
    borders = OxmlElement('w:tblBorders')
    for side in ['top', 'bottom', 'left', 'right', 'insideH', 'insideV']:
        el = OxmlElement('w:' + side); el.set(qn('w:val'), 'single' if side in ('top', 'bottom') else 'nil'); el.set(qn('w:sz'), '7'); el.set(qn('w:color'), '303030'); borders.append(el)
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

# Time per block visit on two assumed links (round trip in s, bandwidth in Mbit/s); an estimate, not a measurement.
LINKS = [(0.010, 1000), (0.100, 20)]
net_s = lambda ex, mib, rtt, mbit: ex * rtt + mib * 2**20 * 8 / (mbit * 1e6)
NETROWS = [('Client gate', '8,192', hw['exact']['visits'], exact_mib, val('exact', 'server_s')),
           ('Client gate', '16,384', pe['visits'], pe['mib'], pe['server_s']),
           ('Degree-15 gate', '16,384', pr['visits'], pr['mib'], pr['server_s'])]
NET = [[net_s(e, m, *l) for l in LINKS] for _, _, e, m, _ in NETROWS]
assert all(NET[2][i] < NET[1][i] and NET[2][i] > NET[0][i] for i in range(2))
late_saved = ex_exact - 1488  # exchanges a late schedule removes per generation

# Growth of the first-round error, read from the trace in Figure 2 (tt[i] is the error after round i + 1).
tt = [v['point'] for v in tr[32, 'first']]
per_round = lambda r0, r1: (tt[r1 - 1] / tt[r0 - 2]) ** (1 / (r1 - r0 + 1)) - 1
grow_from = lambda r: tt[-1] / tt[r - 1]  # growth of an error present after round r, at the measured rates

# Per-block degree-15 and degree-7 error with content-only fits (test 4).
blk15, blk7 = fitrow(fits4, 'wlsr', 15), fitrow(fits4, 'wlsr', 7)
lo15 = min(blk15, key=lambda b: blk15[b]['gate_err']); hi15 = max(blk15, key=lambda b: blk15[b]['gate_err'])

# Saved texts from tests 2 and 4.
def texts(name):
    out = {}
    for r in J(name)['rows']:
        out.setdefault(r['seed'], {})[r['condition']] = r
    return out
T2, T4 = texts('elf_allblocks_v2.json'), texts('elf_allblocks_v4.json')
first_sentence = lambda t: re.match(r'.+?[.!?](?=\s|$)', t.strip(), re.S).group(0)
first_words = lambda t, n=24: ' '.join(t.split()[:n]) + ' …'
def capwords(t, skip_openings=True):
    # Capitalized words, mostly names; sentence and line openings are skipped in the reference text.
    return {m.group(0) for m in re.finditer(r'\b[A-Z][a-z]+\b', t)
            if not (skip_openings and re.search(r'(^|[.!?"“]\s*|\n\s*)$', t[:m.start()]))}
def kept(arm):
    fr = [len(capwords(d['exact']['text']) & capwords(d[arm]['text'], False)) / len(capwords(d['exact']['text']))
          for d in T4.values() if capwords(d['exact']['text'])]
    return sum(fr) / len(fr)
KEPT = {a: kept(a) for a in ('s15_late', 's7_late', 's15_all')}


def judge_pair(a):
    return a['ppl_ratio']['gpt'], a['ppl_ratio']['qwen']


# ---------------------------------------------------------------- all-block narrative
A3 = ab['v3']['arms'] if 'v3' in ab else None
A4 = ab['v4']['arms'] if 'v4' in ab else None
tot_inputs = A1['p15_all']['gate_inputs_total']
b_grew = [b + 1 for b in range(12) if fitrow(fits2, 'wlsr', 15)[b]['B'] > fitrow(fits1, 'wlsr', 15)[b]['B'] + 1e-9]
every_err = [x['state_error']['point'] for v, a, x in ALL if a.endswith('_all')]
pair = lambda a, n=2: f"{a['ppl_ratio']['gpt']['point']:.{n}f} and {a['ppl_ratio']['qwen']['point']:.{n}f}"
ALLBLOCK_INTRO = ("Block 1 alone saves little, so I replaced the gate in all twelve blocks. I ran four tests on the full model, each on 32 fresh paired seeds with the pass rule fixed before generation. "
                  "They differ in calibration and schedule. Test 1 calibrates on every 16th position. Test 2 adds the 12 conditioning positions. Test 3 reuses the test-2 fits with two late degree-15 schedules. "
                  "In test 4 the client evaluates the 12 conditioning positions exactly and the polynomial is fitted to content positions only (“split”). Table 5 lists all thirteen schedules.")
ALLBLOCK_DISCUSSION = [
    f"Test 1 diverged. Its calibration saw only one of the 12 conditioning positions, and the gate inputs at the others exceed the fitted interval from the first round, by up to {diag1['exact_states']['max_ratio']:.2f} times. The server cannot clip under encryption, and a degree-15 polynomial grows quickly outside its interval: with degree 15 in every round, token agreement fell to {100 * A1['p15_all']['agreement']['point']:.0f}% and perplexity rose by {100 * (A1['p15_all']['ppl_ratio']['gpt']['point'] - 1):.0f}% (GPT-2) and {100 * (A1['p15_all']['ppl_ratio']['qwen']['point'] - 1):.0f}% (Qwen).",
    f"Test 2 covered the conditioning positions, which reduced out-of-range inputs to {A2['p15_all']['out_of_range_total']} of about {tot_inputs / 1e9:.0f} billion, but no schedule passed. Degree 7 in every round lowered perplexity by degenerating into repetitive text: entropy fell by {-A2['p7_all']['entropy_change']['point']:.2f} nats and repeated four-grams rose to {100 * A2['p7_all']['rep4']['point']:.0f}% from about 6%. Covering the conditioning tokens also widened the interval in {len(b_grew)} blocks, which cost accuracy on content positions: degree 7 in rounds 25–32 went from a GPT-2 ratio of {A1['p7_late']['ppl_ratio']['gpt']['point']:.2f} in test 1 to {A2['p7_late']['ppl_ratio']['gpt']['point']:.2f}.",
]
if A3:
    ALLBLOCK_DISCUSSION.append(
        f"Test 3 used degree 15 in all blocks only late. The schedule covering rounds 25–32 {'passed' if A3['p15_late']['passed_all'] else 'failed'} (GPT-2 {ci(A3['p15_late']['ppl_ratio']['gpt'], 3)}, Qwen {ci(A3['p15_late']['ppl_ratio']['qwen'], 3)}, {100 * A3['p15_late']['agreement']['point']:.0f}% of tokens matching). "
        f"The schedule starting at round 17 {'passed' if A3['p15_last16']['passed_all'] else 'failed'} ({pair(A3['p15_last16'])}).")
if A4:
    ALLBLOCK_DISCUSSION.append(
        "Test 4 removes the conflict between range and accuracy. The client already decrypts every position for attention, so it can compute the exact feed-forward layer for the 12 conditioning positions (1.2% of the feed-forward work) without an extra exchange, and the server polynomial only has to fit content positions. "
        f"Degree 15 in every round still {'passed' if A4['s15_all']['passed_all'] else 'failed'} ({pair(A4['s15_all'])}). In rounds 25–32 both degree 15 ({pair(A4['s15_late'], 3)}) and degree 7 ({pair(A4['s7_late'], 3)}) passed; the degree-7 schedule had failed in tests 1 and 2.")
ALLBLOCK_DISCUSSION.append(
    f"Across the four tests, every schedule that used a polynomial in all 32 rounds ended with final latent error between {min(every_err):.2f} and {max(every_err):.2f}, although the per-block gate errors were a few percent. "
    + (f"The {WORD[len(passing)]} passing schedules all use the polynomial only in rounds 25–32 and need {best[2]['exchanges']:,} instead of {ex_exact:,} exchanges per generation, {100 * (1 - best[2]['exchanges'] / ex_exact):.0f}% fewer." if passing else "No all-block schedule passed."))

# ---------------------------------------------------------------- title + abstract
doc.add_paragraph('Client assistance for encrypted diffusion language models', 'Title')
p('Jenna Zhao  ·  University of Notre Dame  ·  Updated December 11, 2026')
h2('Abstract')
p("A server that runs a language model on CKKS-encrypted text can evaluate linear layers, but each nonlinearity must either be approximated by a polynomial or sent back to the client, which costs a round trip. "
  "I study this choice for the SwiGLU gate of ELF-B, a 105M-parameter continuous diffusion language model in which errors can carry from one denoising round to the next. "
  f"In an encrypted block, moving the gate to the server cuts client exchanges from four to three, and a weighted degree-15 polynomial lowers the block error from {100*val('quadratic','total_relative_error'):.1f}% (quadratic) to {100*pr['total']:.1f}%, at {pr['mib']:.0f} MiB of traffic per block. "
  f"In full-model generation, a single first-round gate change grows to {100 * q[32, 'first']['relative_final_rms']['point']:.0f}% latent error by round 32. "
  f"In four prespecified tests judged by GPT-2 Large and Qwen2.5-1.5B, every schedule that used polynomial gates in all 32 rounds failed, while {WORD[len(passing)]} schedules restricted to rounds 25–32 passed, lowering client exchanges per generation from {ex_exact:,} to {best[2]['exchanges']:,}. "
  "The model’s conditioning tokens, which carry very large activations, decided several of these outcomes.")

# ---------------------------------------------------------------- 1 introduction
h('1  Introduction')
p('A hosted language model reads every prompt it receives. Homomorphic encryption (HE) lets a client encrypt its input so that the server computes on ciphertexts and only the client can decrypt the result [1]. The CKKS scheme supports addition and multiplication of encrypted real vectors, so matrix products with public weights are natural, but normalization, softmax and activation functions are not. Each nonlinearity must either be replaced by a polynomial the server can evaluate, at a cost in multiplicative depth and accuracy, or be sent back to the client, which decrypts, computes the exact function, re-encrypts and replies. The second option costs one exchange, a round trip of ciphertexts, plus client work.')
p('Diffusion language models (DLMs) make this choice harder. An autoregressive model runs one forward pass per token, while a DLM runs a full-sequence denoising pass K times and each pass reads the state the previous pass wrote. An approximation that is harmless in one pass is applied K times. My proposal asked two questions: what is the minimum client assistance that still yields useful generation, and does an approximation error that is tolerable in one pass compound across the K rounds?')
p('I study one nonlinearity, the SwiGLU gate in every feed-forward layer of ELF-B [4]. ELF-B carries continuous embeddings between rounds and selects tokens only at the final decoder, so a gate error introduced in one round can be traced through all later rounds. I run an encrypted ELF-B block with four gate placements, including the baseline in which the client computes every nonlinearity. Using paired-noise generation, I show that gate errors compound across rounds and that most of the growth happens late. I fit a separate polynomial gate for each block, and in four prespecified tests on the full model I find which schedules keep text quality.')

# ---------------------------------------------------------------- 2 related work
h('2  Related Work')
p('Several systems run transformers on private inputs. THE-X replaces transformer nonlinearities with HE-friendly approximations [9]. Iron [3], BOLT [11] and BumbleBee [12] combine HE for linear layers with interactive two-party protocols for nonlinear ones. NEXUS evaluates a whole transformer non-interactively with polynomial approximations [13], and PUMA runs LLaMA-scale models with secure multiparty computation [14]. These systems target a single forward pass for classification or autoregressive decoding and do not ask how approximation error behaves when a network is applied repeatedly to its own output.')
p('Evaluating a polynomial in the Chebyshev basis is standard in CKKS bootstrapping and activation evaluation [15]. Its accuracy depends on knowing the input interval, since a high-degree polynomial grows quickly outside it. Large language models contain a few activations far larger than the rest [16]; in ELF these occur at the learned conditioning tokens.')
p('Among diffusion language models, Diffusion-LM [17] and ELF [4] denoise continuous embeddings. MDLM [5] and LLaDA [18] denoise discrete masked tokens and commit tokens during sampling, which would force a client step every round under encryption. Song et al. study secure inference for image diffusion models and correct approximation error with an unconditional score [10]. Here the trained weights stay fixed, one gate changes at selected rounds, and I measure how its error carries into later states and into the generated text.')

# ---------------------------------------------------------------- 3 method
h('3  Proposed Method')
h2('3.1  Model and threat model')
p('ELF-B has 12 transformer blocks with hidden width 768, 12 attention heads and a SwiGLU feed-forward layer [4, 6]. The input projection produces two 2,048-dimensional vectors a and b, the gate computes SiLU(a) · b with SiLU(a) = a · sigmoid(a), and an output projection maps the result back to width 768. Twelve learned conditioning tokens (4 mode, 4 time, 4 guidance) precede the 1,024 content positions. I use the authors’ public OpenWebText checkpoint.')
p('The client holds the CKKS secret key. A semi-honest server holds the public weights, the public evaluation keys and the ciphertexts, and learns tensor sizes and the exchange schedule. In the experiments the server runs in a separate process that never receives the secret key.')
h2('3.2  Which operations cross the boundary')
p('In every design the server evaluates all learned projections of the block on ciphertexts, and the client evaluates RMS normalization, rotary embeddings, attention and the residual additions after decryption. The designs differ only in where the feed-forward gate runs (Figure 1, Table 1).')
fig(d / 'protocol.png', 6.5)
cap('Figure 1. Each pair of arrows is an encrypted request and reply. With the polynomial gate the server applies the output projection in the same exchange.')
tab(['Design', 'Gate computation', 'Exchanges per block', 'Gate depth'], [
    ['Client gate (baseline)', 'Server returns a and b; client returns SiLU(a)·b', '4', '0'],
    ['Cached branch', 'Server keeps encrypted b and returns a; client returns SiLU(a); server multiplies', '4', '1'],
    ['Quadratic gate', 'Server evaluates (0.5a + c·a²)·b and the output projection', '3', '2'],
    ['Degree-d gate', 'Server evaluates p_d(a/B)·b and the output projection', '3', '⌈log₂(d + 1)⌉ + 1']],
    [1.6, 3.15, .95, 1.0])
cap('Table 1. An exchange is one batched client request and server reply. B is the fitted input bound of each block. Gate depth counts multiplicative levels for the gate alone; each plaintext-weight product adds one more.')
h2('3.3  Polynomial gates')
p(f'The block-1 quadratic has a fixed linear term, 0.5a + c·a², because SiLU(a) ≈ a/2 near zero. I choose c to minimize the error of the gated product, Σ b²(SiLU(a) − 0.5a − c·a²)², which gives c = {f["calibration"]:.4f} on gate samples from a calibration trajectory. Folding c and 1/c into the two public projections saves one ciphertext multiplication.')
p('For all 12 blocks I fit a separate polynomial on [−B, B], where B is 1.25 times the largest calibration value of |a| in that block, and compare three fits. Chebyshev interpolation approximates SiLU uniformly on the interval. Weighted least squares in the Chebyshev basis weights each calibration sample by b², because an error in SiLU(a) matters in proportion to the b it multiplies. The third fit adds a uniform grid on [−B, B] carrying 1% of the weight, which keeps the polynomial bounded where samples are sparse; this matters because the server cannot clip, so any input beyond the interval is evaluated by the raw polynomial. With k levels the largest usable degree is 2ᵏ − 1, so I test degrees 3, 7 and 15, plus 2.')
p('The fits use a 32-round calibration trajectory (seed 31873) and are checked on a second trajectory (seed 31874). Sections 4.5 and 4.6 compare three choices of calibration positions: every 16th position; every 16th position plus the 12 conditioning positions; and content positions only, with the client evaluating the conditioning positions exactly.')
h2('3.4  Encrypted arithmetic')
p('I use TenSEAL [2] on Microsoft SEAL, with each content position in its own packed vector and biases folded into an extra input coordinate. The client re-encrypts at every exchange, so no design needs bootstrapping. The client, cached and quadratic designs use ring degree 8,192, scale 2³³ and moduli of 43, 4 × 33 and 43 bits. The degree-15 server path (projection, polynomial, product with b, output projection) needs seven levels, so it uses ring degree 16,384, scale 2³⁸ and moduli of 50, 8 × 38 and 50 bits, and evaluates the polynomial in the power basis of a/B with 1/B folded into the projection.')
h2('3.5  Generation and paired comparisons')
p('All text-quality experiments generate 1,024 content positions with the full ELF-B in float32 using the authors’ stochastic sampler. For each seed, the initial noise, time grid and every stochastic update are drawn once and replayed in every variant (arm), so two arms that share a seed differ only in the gate. The final decoder call stays exact.')

# ---------------------------------------------------------------- 4 evaluation
h('4  Experimental Evaluation')
h2('4.1  Setup')
p('ELF-B was trained on OpenWebText. The proposal concerns unconditional generation, so the evaluation data are generated texts: 64 paired seeds per round budget for the main comparison and 32 fresh seeds for each of five prespecified tests. The cost baseline is the client-gate design, in which the client computes every nonlinearity; the quality baseline is exact ELF-B on the same seed. '
  'Cost is measured in client exchanges, ciphertext bytes in both directions, server and client time, and multiplicative levels. Quality is measured by relative latent error, token agreement with the exact output, and generative perplexity under GPT-2 Large [7], as in ELF, and Qwen2.5-1.5B [8]. Unigram entropy and the fraction of repeated four-grams catch low-diversity text that a judge would score as predictable.')
p('Intervals are 95% paired bootstrap intervals over whole seeds (4,000 resamples). A prespecified test passes if both judges’ upper bound on the perplexity ratio is at most 1.10 and the lower bound on the entropy change is at least −0.10 nats. Experiments ran on an Apple M5 with 24 GB of memory; CKKS used four CPU threads.')

h2('4.2  An encrypted ELF-B block')
p('I captured the first four content positions at the input to block 1 on three seeds and ran each design under encryption. Relative error is the Euclidean norm of the difference divided by the norm of the reference. I compare each decrypted output with the same circuit in floating point (encryption error) and with the original block.')
rows_ = [[lab[a], '8,192', hw[a]['visits'], f"{val(a, 'mib'):.2f}", f"{val(a, 'server_s'):.0f}", pc_(val(a, 'ckks_relative_error')), pc_(val(a, 'total_relative_error'))] for a in ('exact', 'cached', 'quadratic')]
rows_ += [[n, '16,384', P15[a]['visits'], f"{P15[a]['mib']:.2f}", f"{P15[a]['server_s']:.0f}", pc_(P15[a]['ckks']), pc_(P15[a]['total'])]
          for n, a in [('Client gate', 'exact'), ('Cached branch', 'cached'), ('Degree-15 gate', 'poly')]]
tab(['Design', 'Ring', 'Exchanges', 'Payload MiB', 'Server s', 'Encryption error', 'Error vs exact block'], rows_, [1.35, .7, .85, .9, .75, 1.1, 1.15])
cap('Table 2. Each design ran on four content positions, and the table reports medians over three inputs. Payload counts both directions. Ring-8,192 timings were measured alongside other jobs.')
p(f"Table 2 gives the results. At ring degree 8,192 the quadratic gate removes one exchange and {100 * (1 - quad_mib / exact_mib):.0f}% of the bytes, but the block output then differs from the exact block by {100 * val('quadratic', 'plain_relative_error'):.1f}%. Caching the second branch keeps the exact gate and saves {100 * (1 - cached_mib / exact_mib):.0f}% of the bytes. Encryption itself adds very little error in every design. "
  f"The degree-15 gate needs ring degree 16,384. There it cuts the block error to {100 * pr['plain']:.1f}% with the same three exchanges, and uses {100 * (1 - pr['mib'] / pe['mib']):.0f}% fewer bytes and {100 * (1 - pr['server_s'] / pe['server_s']):.0f}% less server time than the client gate. Its {pr['mib']:.0f} MiB payload is {pr['mib'] / quad_mib:.1f} times the quadratic’s at ring degree 8,192, and the one-time evaluation keys grow from {f['key_bytes'] / 2**20:.0f} MiB to {P15['context_mib']:.0f} MiB. Higher degree buys accuracy with ciphertext size, not with exchanges.")
tab(['Design', 'Ring', 'Exchanges', 'Payload MiB', 'Network s, nearby', 'Network s, slow', 'Server s'],
    [[n, r, e, f'{m:.1f}', f'{a:.2f}', f'{b:.1f}', f'{sv:.0f}'] for (n, r, e, m, sv), (a, b) in zip(NETROWS, NET)],
    [1.3, .7, .85, .9, 1.05, .95, .75])
cap(f'Table 3. Network time is exchanges × round-trip time plus payload ÷ bandwidth. The links are assumed: nearby is a {1000 * LINKS[0][0]:.0f} ms round trip at {LINKS[0][1] / 1000:.0f} Gbit/s, slow is {1000 * LINKS[1][0]:.0f} ms at {LINKS[1][1]} Mbit/s. Payload and server time are the measured medians from Table 2.')
p(f"Table 3 turns these measurements into an estimated time per block visit. At ring degree 16,384 the degree-15 gate is faster than the client gate on both links, but mostly because it sends fewer bytes: the saved round trip is worth {1000 * LINKS[0][0]:.0f} or {1000 * LINKS[1][0]:.0f} ms, while the smaller payload saves {NET[1][0] - NET[2][0] - LINKS[0][0]:.1f} or {NET[1][1] - NET[2][1] - LINKS[1][0]:.0f} s. Against the client gate at ring degree 8,192 it is slower on both links, because its larger ciphertexts take longer to send than one round trip takes. "
  f"In every case the server’s CPU time, minutes per block, outweighs the network. A late schedule removes {late_saved} round trips per generation, about {late_saved * LINKS[0][0]:.0f} s on the nearby link and {late_saved * LINKS[1][0]:.0f} s on the slow one. The exchange savings therefore matter once the server is fast, and only if the larger ring does not cost more in bytes than the round trips save.")

h2('4.3  Errors carry across denoising rounds')
p('To measure compounding I applied the block-1 quadratic either in the first round only or in every round, with all other gates exact. Figure 2 traces the latent error round by round.')
fig(d / 'elf_state_error.png', 6.2)
cap('Figure 2. The curves show the mean relative latent error after each round on 48 seeds, with paired 95% intervals, on a logarithmic axis.')
p(f"At 32 rounds the first-round change produced {100 * tr[32, 'first'][0]['point']:.2f}% latent error after that round. With no further change, the error grew to {ci(q[32, 'first']['relative_final_rms'])} at the final state, and {ci(q[32, 'first']['agreement'], 1, 100)}% of token positions matched the exact output. Applying the gate every round raised the final error to {ci(q[32, 'every']['relative_final_rms'])} and cut agreement to {ci(q[32, 'every']['agreement'], 1, 100)}%. Most of the absolute growth happens in the last eight rounds, when the latent state commits to tokens. So the answer to the second question is yes: an error that is small in one pass is amplified by later passes.")
p(f"The trace also shows how fast an error grows in each round. In rounds 2–8 the first-round error grows by about {100 * per_round(2, 8):.0f}% per round, in rounds 9–24 by about {100 * per_round(9, 24):.0f}% and in rounds 25–32 by about {100 * per_round(25, 32):.0f}%. The model is therefore not less sensitive late in generation; it is more sensitive. Late schedules pass because a late error has few rounds left to grow. At the measured rates, an error present after round 25 grows about {grow_from(25):.0f}-fold by round 32, while the first-round error grew about {round(grow_from(1), -2):,.0f}-fold. This reading assumes the growth rate does not depend on when an error enters, which holds while errors are small.")
p('Agreement measures fidelity to one sampled text, not quality. At seed 811 the exact 32-round output begins “This design is the one we saw earlier in our recent review.” With the every-round gate it begins “This song is popular among the viewer and viewers.” Both are fluent openings of different documents.')

h2('4.4  Text quality and the late block-1 schedule')
tab(['K', 'Block-1 gate', 'GPT-2 PPL', 'GPT-2 ratio [95% CI]', 'Qwen ratio [95% CI]', 'Entropy', 'Repeat-4'],
    [[k, qlab[a], f"{q[k, a]['ppl']['point']:.1f}", ci(q[k, a]['ppl_ratio'], 3), ci(second[k, a]['ppl_ratio'], 3), f"{q[k, a]['entropy']['point']:.2f}", f"{100 * q[k, a]['rep4']['point']:.1f}%"] for k in (8, 32) for a in ('exact', 'first', 'every')],
    [.45, 1.2, .75, 1.45, 1.45, .65, .75])
cap('Table 4. K is the number of denoising rounds, and each row covers 64 paired texts. Ratios divide perplexity by that of exact ELF-B at the same K. Entropy (nats) and Repeat-4, the fraction of repeated four-grams, use GPT-2 tokens.')
p(f"Table 4 gives the judge scores. At 32 rounds both judges estimated about 4% higher perplexity for the every-round gate, with intervals that include no change (GPT-2 {ci(q[32, 'every']['ppl_ratio'], 3)}, Qwen {ci(second[32, 'every']['ppl_ratio'], 3)}), and entropy did not change. Neither judge found the text after a single first-round change worse. At eight rounds both judges scored the modified text as more predictable without a loss of entropy. The exact arm matches the published reference (perplexity {q[32, 'exact']['ppl']['point']:.1f} against 24.1).")
p(f"Because most of the divergence arises late, I then tested a schedule that keeps the exact gate in rounds 1–24 and uses the quadratic in rounds 25–32, on 32 fresh seeds. It passed: the perplexity ratio was {ci(hold['ppl_ratios']['gpt'], 3)} under GPT-2 Large and {ci(hold['ppl_ratios']['qwen'], 3)} under Qwen, the entropy change was {ci(hold['entropy_change'], 3)} nats, and {100 * hold['agreement']['point']:.1f}% of tokens matched the exact output. In block 1 alone, however, this saves only 8 of 128 exchanges.")

h2('4.5  Fitting a server gate for every block')
fig(d / 'gate_fits.png', 6.2)
cap('Figure 3. The vertical axis shows the held-out gate error, the norm of (p(a) − SiLU(a))·b divided by the norm of SiLU(a)·b, on a logarithmic scale. The calibration includes the conditioning positions.')
p(f"Figure 3 compares the fits. Reusing the block-1 quadratic in other blocks fails: its error exceeds 100% in {len(quad_bad)} of the 12 blocks, where the inputs have much wider ranges (B reaches {max(r['B'] for r in w2[('wlsr', 15)].values()):.0f} in block 12, against {w2[('wlsr', 15)][0]['B']:.1f} in block 1). Uniform Chebyshev interpolation at degree 15 gives {100 * c15lo:.0f}–{100 * c15hi:.0f}% error, because it spends accuracy evenly over an interval the inputs rarely fill. The b²-weighted fit with the domain penalty gives {100 * rng(w2[('wlsr', 2)])[0]:.0f}–{100 * rng(w2[('wlsr', 2)])[1]:.0f}% at degree 2, {100 * rng(w2[('wlsr', 7)])[0]:.0f}–{100 * rng(w2[('wlsr', 7)])[1]:.0f}% at degree 7 and {100 * q15lo:.1f}–{100 * q15hi:.1f}% at degree 15. Without the penalty the degree-15 fit was unstable under the other two calibrations, with held-out error up to {fitrow(fits1, 'wls', 15)[8]['gate_err']:.0f} times the size of the gated product.")
p(f"The interval also has to cover every position the server evaluates. Sampling every 16th position sees only one of the 12 conditioning positions, and on the others the model’s own states exceeded the fitted interval from the first round, reaching {diag1['exact_states']['max_ratio']:.2f} B. A degree-15 polynomial evaluated at 1.5 B is larger than SiLU by orders of magnitude. Adding the conditioning positions to the calibration widened B in {len(b_grew)} blocks and left almost no inputs out of range.")

h2('4.6  Replacing the gate in all twelve blocks')
p(ALLBLOCK_INTRO)
rows = []
for v in VERS:
    for arm, a in ab[v]['arms'].items():
        g, w = judge_pair(a)
        rows.append([v[1], armlab[arm], f"{a['exchanges']:,}", ci(g, 2), ci(w, 2), ci(a['entropy_change'], 2), f"{100 * a['agreement']['point']:.0f}%", 'pass' if a['passed_all'] else 'fail'])
tab(['Test', 'Server gate in all 12 blocks', 'Exch.', 'GPT-2 ratio [95% CI]', 'Qwen ratio [95% CI]', 'Entropy change', 'Token match', 'Result'], rows,
    [.42, 1.5, .62, 1.02, 1.02, 1.06, .5, .48], size=7.6)
cap(f"Table 5. Each test uses 32 fresh paired seeds against exact ELF-B. Exch. is client exchanges per generation; exact ELF-B needs {ex_exact:,} (4 per block, 12 blocks, 32 rounds, plus the decoder call). In the “split” schedules the client evaluates the 12 conditioning positions exactly.")
for para in ALLBLOCK_DISCUSSION:
    p(para)
EX = [('Test 4, seed 2303', 'Exact', T4[2303]['exact'], first_sentence)] + \
     [('', f"{armlab[a].replace(', split', '')} ({'pass' if ab['v4']['arms'][a]['passed_all'] else 'fail'})", T4[2303][a], first_sentence) for a in ('s15_late', 's7_late', 's15_all')] + \
     [('Test 2, seed 2104', 'Exact', T2[2104]['exact'], first_words), ('', 'Degree 7, rounds 1–32 (fail)', T2[2104]['p7_all'], first_words)]
p("Table 6 shows what these scores look like to a reader. In the passing late schedules the text keeps the exact output’s topic and sentence structure and changes individual words. With degree 15 in every round the opening still resembles the exact text, but the company and the claim change, and only "
  f"{100 * T4[2303]['s15_all']['agreement']:.0f}% of the token positions match; in seeds 2301, 2302 and 2304 it starts a different document from the first sentence. Degree 7 in every round shows how a judge can be fooled: it repeats a few words, which both judges find predictable (perplexity ratios {pair(A2['p7_all'])}), and only the entropy test catches it.")
tab(['Seed', 'Schedule', 'Generated text', 'Token match'],
    [[sd, lb, fn(r['text']), f"{100 * r['agreement']:.0f}%"] for sd, lb, r, fn in EX], [1.0, 1.45, 3.4, .65], size=8.2)
cap('Table 6. Test-4 schedules evaluate the 12 conditioning positions on the client. Each text has 1,024 positions; token match is over the whole text.')
p(f"The excerpts also show a risk that fluency scores miss. The passing degree-15 schedule changed the person’s name in the first sentence of seed 2303. Over the 32 test-4 seeds, on average {100 * KEPT['s15_late']:.0f}% of the capitalized words in each exact text (excluding sentence openings; mostly names) also appear in the degree-15 late output, {100 * KEPT['s7_late']:.0f}% in the degree-7 late output and {100 * KEPT['s15_all']:.0f}% with degree 15 in every round.")

# ---------------------------------------------------------------- 5 conclusion
h('5  Conclusion and Future Work')
p(f"Moving the SwiGLU gate to the server saves one of four client exchanges per encrypted ELF-B block, and a weighted degree-15 polynomial keeps the block error below 1%, at the cost of a larger CKKS ring. Whether that saving holds during generation depends on when the polynomial is used. A gate error introduced only in round 1 grows to {100*q[32,'first']['relative_final_rms']['point']:.0f}% of the latent norm by round 32, every schedule that used polynomial gates in all rounds failed the quality test, and {WORD[len(passing)]} schedules confined to rounds 25–32 passed, cutting client exchanges per generation from {ex_exact:,} to {best[2]['exchanges']:,}. The conditioning tokens decided several of these outcomes: the polynomial must either cover their large activations or leave them to the client, which costs no extra exchange.")
p(f"The saving is modest. The passing schedules remove {late_saved} of {ex_exact:,} exchanges, and with the measured CPU costs the server’s computation takes far longer than those round trips; against the smaller ring, the larger degree-15 ciphertexts also cost more transfer time than the round trips save (Table 3). Round trips become the cost that matters only once the server is fast, so the next step is an encrypted multi-block pass on GPU with server-side attention and packed positions, which would measure the savings directly; the quality results here come from plaintext simulation of the full model, and the encrypted runs cover a single block. Reducing the {P15['context_mib']:.0f} MiB key context and the {pr['mib']:.0f} MiB per-block payload would help the same comparison.")
p(f"Three questions about the error dynamics remain. First, the growth rates in Section 4.3 come from one perturbation made in round 1; changing a single middle or late round and following its error would test directly whether late rounds are safe only because few rounds remain. Second, the polynomial error varies by block: with content-only fits it ranges from {100 * blk15[lo15]['gate_err']:.1f}% in block {lo15 + 1} to {100 * blk15[hi15]['gate_err']:.1f}% in block {hi15 + 1} at degree 15, and from {100 * min(r['gate_err'] for r in blk7.values()):.0f}% to {100 * max(r['gate_err'] for r in blk7.values()):.0f}% at degree 7. A schedule that starts the polynomial earlier in the accurate blocks and keeps the client gate longer in the others might save more exchanges than one schedule for all blocks. Third, ELF-B is one model. Compounding should also appear in other continuous diffusion models such as Diffusion-LM, which pass a latent state between rounds. Masked models such as MDLM and LLaDA choose tokens between rounds, so the client takes part in every round anyway, and whether late rounds are also the safe ones there is open.")
p("All texts in this study are unconditional, and the change of a name in Table 6 shows that a fluent passage can still lose a detail. Prompted generation, for example a story prompt that names a character, would test whether a schedule keeps the details a user asked for. Since the judges accept diverged samples, an encrypted DLM might also aim for distributional rather than sample-level fidelity.")
p('Code, test protocols and generated texts are in Reproduction.zip.')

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
    para = p(s)
    para.paragraph_format.space_after = Pt(3); para.paragraph_format.line_spacing = 1.03
    for r in para.runs:
        r.font.size = Pt(9)
doc.core_properties.title = 'Client assistance for encrypted diffusion language models'
doc.core_properties.author = 'Jenna Zhao'
doc.save(d / 'Zhao - Project Report.docx')
print('saved')
