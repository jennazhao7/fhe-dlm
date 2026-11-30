// Build results/course_review/Project Presentation.pptx in the proposal deck's plain style.
// Run from the repo root: NODE_PATH=<dir with pptxgenjs> node scripts/course_review/build_slides.js
const fs = require('fs');
const path = require('path');
const pptxgen = require('pptxgenjs');

const D = process.env.RESULTS || 'results/course_review';
const J = (n) => JSON.parse(fs.readFileSync(path.join(D, n), 'utf8'));
const F = J('findings.json'), HOLD = J('holdout_decision.json'), AB = J('allblock_decision.json');
const QW = J('elf_quality_qwen.json').summary, FITS = J('gate_fits_v2.json').rows;
const DIAG1 = J('range_diagnostic.json').results, MD = J('ancillary_mdlm_encrypted_64.json');
const BIG = J('elf_ckks_poly15.json');
const med = (xs) => { const s = [...xs].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const bigArm = (arm) => {
  const rs = BIG.records.filter((r) => r.arm === arm);
  return {
    mib: med(rs.map((r) => r.stages.reduce((a, s) => a + s.up + s.down, 0) / 2 ** 20)),
    server: med(rs.map((r) => r.stages.reduce((a, s) => a + s.server_s, 0))),
    plain: med(rs.map((r) => r.plain_relative_error)), ckks: med(rs.map((r) => r.ckks_relative_error)),
    total: med(rs.map((r) => r.total_relative_error)), visits: rs[0].stages.length,
  };
};
const P15 = bigArm('poly'), E16 = bigArm('exact');
const hw = F.hardware, Q = {}; F.quality.forEach((r) => (Q[r.K + r.condition] = r));
const QQ = {}; QW.forEach((r) => (QQ[r.K + r.condition] = r));
const TR = {}; F.trajectory.forEach((r) => (TR[r.K + r.arm] = r.trace));
const V1 = AB.v1, V2 = AB.v2, A2 = V2.arms;
const VERS = ['v1', 'v2', 'v3', 'v4'].filter((v) => AB[v]);
const ARMLAB = { p15_all: 'Degree 15, every round', p7_all: 'Degree 7, every round', p7_late: 'Degree 7, rounds 25–32', p2_late: 'Degree 2, rounds 25–32',
  p15_late: 'Degree 15, rounds 25–32', p15_last16: 'Degree 15, rounds 17–32', s15_all: 'Degree 15, every round, split', s15_late: 'Degree 15, rounds 25–32, split', s7_late: 'Degree 7, rounds 25–32, split' };
const ALL = []; VERS.forEach((v) => Object.entries(AB[v].arms).forEach(([a, x]) => ALL.push({ v, a, x })));
const passing = ALL.filter((r) => r.x.passed_all);
const deg = (a) => parseInt(a.match(/\d+/)[0], 10);
const best = passing.length ? passing.reduce((p, q) => ((p.x.exchanges < q.x.exchanges || (p.x.exchanges === q.x.exchanges && deg(p.a) <= deg(q.a))) ? p : q)) : null;
const EX = V1.exchanges_exact;
const pct = (x, n = 0) => (100 * x).toFixed(n) + '%';
const r3 = (v) => `${v.point.toFixed(3)} [${v.ci95[0].toFixed(3)}, ${v.ci95[1].toFixed(3)}]`;
const r2 = (v) => v.point.toFixed(2);

// ---------------------------------------------------------------- style (from the proposal deck)
const INK = '1B2430', BLUE = '2C5F9E', ORANGE = 'A4520F', ORANGE2 = 'C8671C', MUTED = '5A6573';
const BG = 'F5F3EE', CARD = 'FBFAF7', BLUEFILL = 'E6EDF6', ORFILL = 'F7E9DC', SAND = 'EBE7DE';
const FONT = 'IBM Plex Sans';
const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5 in, as in the proposal
pres.author = 'Jenna Zhao';
pres.title = 'Client-Assisted Encrypted Inference for Diffusion Language Models';
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
const X0 = 0.6, W = 12.1;

function content(kicker, title, notes) {
  const s = pres.addSlide();
  s.background = { color: BG };
  s.addText(kicker.toUpperCase(), { x: X0, y: 0.42, w: W, h: 0.3, fontFace: FONT, fontSize: 11, bold: true, color: BLUE, margin: 0, isTextBox: true });
  s.addText(title, { x: X0, y: 0.75, w: W, h: 0.75, fontFace: FONT, fontSize: 30, bold: true, color: INK, margin: 0, valign: 'top', isTextBox: true });
  s.addText(`${n_slide}`, { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 10, color: MUTED, align: 'right', margin: 0, isTextBox: true });
  n_slide += 1;
  if (notes) s.addNotes(notes);
  return s;
}
let n_slide = 2;
function box(s, x, y, w, h, { fill = CARD, line = BLUE, dash = undefined, title, titleColor, body, size = 15, bodyColor = INK } = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: line ? { color: line, width: 1.5, dashType: dash } : { type: 'none' }, rectRadius: 0.08 });
  const parts = [];
  if (title) parts.push({ text: title, options: { bold: true, color: titleColor || line || INK, fontSize: size + 1, breakLine: true } });
  if (body) (Array.isArray(body) ? body : [body]).forEach((b, i, arr) => parts.push({ text: b, options: { color: bodyColor, fontSize: size, breakLine: i < arr.length - 1, paraSpaceBefore: i === 0 && title ? 4 : 2 } }));
  s.addText(parts, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: h - 0.24, fontFace: FONT, valign: 'top', margin: 0, isTextBox: true });
}
function table(s, head, rows, { x = X0, y = 1.75, w = W, colW, size = 14, hl = [], rowH = 0.48 } = {}) {
  const cell = (t, i, j) => ({ text: String(t), options: { fontFace: FONT, fontSize: size, color: i === 0 ? 'FFFFFF' : INK, bold: i === 0 || hl.includes(i), fill: { color: i === 0 ? INK : (hl.includes(i) ? BLUEFILL : (i % 2 ? CARD : 'FFFFFF')) }, valign: 'middle', margin: [4, 8, 4, 8] } });
  const data = [head, ...rows].map((r, i) => r.map((t, j) => cell(t, i, j)));
  s.addTable(data, { x, y, w, colW, border: { type: 'solid', color: 'D4D9DE', pt: 0.75 }, rowH });
}
function note(s, text, y, { color = INK, size = 16, bold = false, h = 0.6 } = {}) {
  s.addText(text, { x: X0, y, w: W, h, fontFace: FONT, fontSize: size, color, bold, margin: 0, valign: 'top', isTextBox: true });
}

// ---------------------------------------------------------------- 1 title
{
  const s = pres.addSlide(); s.background = { color: INK };
  s.addText('CLASS PROJECT · FINAL PRESENTATION', { x: X0, y: 2.0, w: W, h: 0.35, fontFace: FONT, fontSize: 13, color: 'E59A55', margin: 0, isTextBox: true });
  s.addText('Client-Assisted Encrypted Inference for Diffusion Language Models', { x: X0, y: 2.45, w: 11.5, h: 1.6, fontFace: FONT, fontSize: 40, bold: true, color: 'FFFFFF', margin: 0, valign: 'top', isTextBox: true });
  s.addText('How much must the client help, and does the approximation error compound across rounds?', { x: X0, y: 4.15, w: 11.5, h: 0.5, fontFace: FONT, fontSize: 18, color: 'D5DAE0', margin: 0, isTextBox: true });
  s.addText('Jenna Zhao · University of Notre Dame · December 1, 2026', { x: X0, y: 6.6, w: W, h: 0.3, fontFace: FONT, fontSize: 12, color: '9AA4AE', margin: 0, isTextBox: true });
  s.addNotes('About 15 seconds. In September I proposed running a diffusion language model on encrypted text and measuring how little the user\'s device has to help. This talk reports what worked, what broke, and what that says about the two questions I asked.');
}

// ---------------------------------------------------------------- 2 problem
{
  const s = content('1 · What problem are we solving?', 'Every nonlinear step forces a choice',
    'About 50 seconds. With homomorphic encryption the server computes on ciphertexts and never sees the prompt. Matrix products with public weights are cheap. Nonlinear functions are not. At each one there are two options. The server can evaluate a polynomial: everything stays encrypted, but it costs multiplicative depth and accuracy. Or the server sends the value back to the client, who decrypts, computes the exact function, re-encrypts, and returns it: exact, but a round trip. The goal is the least client help that still gives good text.');
  box(s, X0, 1.85, 5.85, 2.0, { title: 'Approximate on the server', line: BLUE, size: 18, body: ['Enc(h) → polynomial p(h) → Enc(p(h))', 'Stays encrypted. Costs multiplicative depth and some accuracy.'] });
  box(s, 6.85, 1.85, 5.85, 2.0, { title: 'Hand it to the client', line: ORANGE2, titleColor: ORANGE, size: 18, body: ['Enc(h) → decrypt, exact f, re-encrypt → Enc(f(h))', 'Exact. Costs a round trip and client compute.'] });
  box(s, X0, 4.2, W, 1.25, { fill: SAND, line: null, title: 'Setting', titleColor: INK, size: 17, body: 'Semi-honest server, public model weights. The client holds the CKKS secret key. The server computes every linear layer on ciphertexts.' });
  note(s, 'Goal: as little client involvement as possible, while the text stays good.', 5.85, { bold: true, size: 18 });
}

// ---------------------------------------------------------------- 3 DLM question
{
  const s = content('1 · What problem are we solving?', 'A diffusion LM runs the whole network K times',
    'About 45 seconds. A diffusion language model starts from noise and denoises the whole sequence K times. Each pass reads the state the previous pass wrote. That gives the two questions from my proposal. First, what is the minimum client help that still gives useful text? Second, does an error that is harmless in one pass build up over K passes? I use ELF-B, a continuous diffusion model, because it makes no discrete decision between rounds, so nothing forces the client into the loop between passes.');
  const ys = 1.95; const items = ['noise', 'Denoise', 'state', 'Denoise', '···', 'Denoise', 'text'];
  let x = X0;
  items.forEach((t) => {
    const isD = t === 'Denoise'; const w = isD ? 1.6 : (t === '···' ? 0.7 : 1.25);
    if (t === '···') s.addText(t, { x, y: ys, w, h: 0.6, fontFace: FONT, fontSize: 18, color: MUTED, align: 'center', margin: 0, isTextBox: true });
    else { s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: ys, w, h: 0.6, fill: { color: isD ? BLUE : CARD }, line: { color: isD ? BLUE : '9AA4AE', width: 1 }, rectRadius: 0.08 });
      s.addText(t, { x, y: ys, w, h: 0.6, fontFace: FONT, fontSize: 15, bold: isD, color: isD ? 'FFFFFF' : INK, align: 'center', valign: 'middle', margin: 0, isTextBox: true }); }
    x += w + 0.3;
  });
  box(s, X0, 3.0, 5.85, 1.75, { title: 'QUESTION 1', line: BLUE, body: 'What is the minimum client assistance that keeps generation useful while the server sees only ciphertexts?', size: 18 });
  box(s, 6.85, 3.0, 5.85, 1.75, { title: 'QUESTION 2', line: ORANGE2, titleColor: ORANGE, body: 'Does an error that is tolerable in one pass compound across the K rounds?', size: 18 });
  note(s, 'Model: ELF-B (105M parameters, 12 blocks), public OpenWebText checkpoint. Studied nonlinearity: the SwiGLU gate SiLU(a)·b in every block.', 5.2, { color: MUTED, size: 15 });
}

// ---------------------------------------------------------------- 4 prior work
{
  const s = content('2 · How does this relate to prior work?', 'Prior private inference studies a single forward pass',
    'About 45 seconds. Interactive systems such as Iron, BOLT and BumbleBee use encryption for linear layers and two-party protocols for nonlinear ones. Non-interactive systems such as THE-X and NEXUS replace nonlinearities with polynomials. All of them evaluate one forward pass. Song and colleagues looked at encrypted image diffusion. What is new here is a text diffusion model whose own output is fed back many times, so I can measure whether an approximation error carries from one pass into the next.');
  table(s, ['Line of work', 'Examples', 'How nonlinearities are handled', 'Repeated passes?'], [
    ['Interactive 2PC + HE', 'Iron, BOLT, BumbleBee', 'Client and server run a protocol', 'No'],
    ['Non-interactive HE', 'THE-X, NEXUS', 'Polynomial approximations on the server', 'No'],
    ['Encrypted image diffusion', 'Song et al. (ICLR 2026)', 'Approximate, correct with an unconditional score', 'Image denoising'],
    ['This project', 'ELF-B text diffusion', 'Choose per gate and per round: client or polynomial', 'Yes, 32 rounds'],
  ], { colW: [2.8, 2.8, 4.5, 2.0], size: 15, hl: [4] });
}

// ---------------------------------------------------------------- 5 approach
{
  const s = content('3 · Research approach', 'Four places to compute the gate in one encrypted block',
    'About 60 seconds. The server computes every learned matrix product on ciphertexts. The client handles normalization and attention after decryption. The four designs differ only in the feed-forward gate. The client gate is the naive baseline from my proposal: the client computes the nonlinearity. Caching keeps the gate exact but sends less data. The polynomial gates let the server do the gate and the output projection in one request, saving one of four exchanges. Higher degree means lower error but more depth. Every design re-encrypts at each exchange, so no bootstrapping. The per-block fits weight the error by b squared, because SiLU of a is multiplied by b, and a small penalty keeps the polynomial bounded on its interval.');
  table(s, ['Design', 'Who computes SiLU(a)·b', 'Exchanges per block', 'Gate depth'], [
    ['Client gate (naive baseline)', 'Client, exactly', '4', '0'],
    ['Cached branch', 'Client returns SiLU(a); server multiplies by b', '4', '1'],
    ['Quadratic gate', 'Server: (0.5a + c·a²)·b', '3', '2'],
    ['Degree-15 gate', 'Server: per-block Chebyshev-basis fit p(a/B)·b', '3', '5'],
  ], { colW: [3.1, 5.0, 2.0, 2.0], size: 14, y: 1.6 });
  s.addImage({ path: path.join(D, 'protocol.png'), x: 1.6, y: 4.2, w: 8.6, h: 8.6 / 2.922, altText: 'One block: client gate needs four server exchanges, polynomial gate three' });
}

// ---------------------------------------------------------------- 6 setup
{
  const s = content('3 · Evaluation', 'Data, baselines and metrics',
    'About 40 seconds. There is no external dataset: the proposal is about unconditional generation, so I generate 1,024-token texts from the OpenWebText checkpoint. Every comparison is paired. The same seed gives the same noise in both arms, so the only difference is the gate. Quality is perplexity under two independent judges, GPT-2 Large as in the ELF paper and Qwen2.5-1.5B, plus entropy to catch boring text. Before each confirmatory test I wrote down the pass rule.');
  box(s, X0, 1.8, 3.9, 3.6, { title: 'Data', line: BLUE, size: 16, body: ['ELF-B trained on OpenWebText', 'Generated 1,024-token texts, 8 or 32 rounds', 'Paired noise: same seed, same draws in every arm', '64 seeds + 5 × 32 fresh seeds'] });
  box(s, 4.7, 1.8, 3.9, 3.6, { title: 'Cost', line: ORANGE2, titleColor: ORANGE, size: 16, body: ['Client exchanges', 'Ciphertext bytes, both directions', 'Server and client time', 'Multiplicative levels; bootstraps', 'Baseline: client gate'] });
  box(s, 8.8, 1.8, 3.9, 3.6, { title: 'Quality', line: BLUE, size: 16, body: ['Perplexity ratio to exact ELF under GPT-2 Large and Qwen2.5-1.5B', 'Unigram entropy, repeats', 'Latent error, token agreement'] });
  note(s, 'Pass rule, fixed before each test: both judges’ upper 95% bound on the perplexity ratio ≤\u00a01.10, and the entropy drop at most 0.10\u00a0nats.', 5.75, { bold: true, size: 16 });
}

// ---------------------------------------------------------------- 7 encrypted block
{
  const s = content('4 · Key findings', 'Encrypted block: one fewer exchange',
    `About 65 seconds. This is a real CKKS run of the first trained ELF block: separate client and server processes, the server never holds the secret key, four positions, three inputs. Moving the gate to the server as a quadratic drops one exchange and cuts the traffic by 40 percent. Encryption itself adds almost no error. The error comes from the polynomial. Degree 15 brings the function error down to about ${pct(P15.plain, 1)}, but it needs seven levels, so a ring twice as large and bigger ciphertexts. Fewer exchanges, but not free.`);
  const m = (a, k) => hw[a][k].median;
  table(s, ['Design', 'Ring', 'Exchanges', 'Payload', 'Server time', 'Error vs exact block'], [
    ['Client gate', '8,192', '4', m('exact', 'mib').toFixed(2) + ' MiB', m('exact', 'server_s').toFixed(0) + ' s', pct(m('exact', 'total_relative_error'), 3)],
    ['Cached branch', '8,192', '4', m('cached', 'mib').toFixed(2) + ' MiB', m('cached', 'server_s').toFixed(0) + ' s', pct(m('cached', 'total_relative_error'), 3)],
    ['Quadratic gate', '8,192', '3', m('quadratic', 'mib').toFixed(2) + ' MiB', m('quadratic', 'server_s').toFixed(0) + ' s', pct(m('quadratic', 'total_relative_error'), 1)],
    ['Client gate', '16,384', String(E16.visits), E16.mib.toFixed(2) + ' MiB', E16.server.toFixed(0) + ' s', pct(E16.total, 3)],
    ['Degree-15 gate', '16,384', String(P15.visits), P15.mib.toFixed(2) + ' MiB', P15.server.toFixed(0) + ' s', pct(P15.total, 1)],
  ], { colW: [2.6, 1.3, 1.5, 2.1, 2.0, 2.6], size: 15, hl: [3, 5] });
  note(s, `Encryption adds almost no error (${pct(P15.ckks, 3)} for degree 15); the polynomial is the error source. Degree 15 cuts block error to ${pct(P15.total, 1)} but needs 7 levels → ring 16,384, ${(P15.mib / m('quadratic', 'mib')).toFixed(1)}× the quadratic’s bytes.`, 5.0, { color: BLUE, bold: true, size: 15 });
  note(s, 'Four content positions, first block, medians over 3 inputs. Ring-8,192 times overlapped with other jobs.', 6.3, { color: MUTED, size: 12 });
}

// ---------------------------------------------------------------- 8 compounding
{
  const s = content('4 · Key findings', 'Errors compound across denoising rounds',
    `About 65 seconds. This answers question 2. I changed the gate in block 1 only in the first of 32 rounds and then switched back. After that round the latent state differed by ${pct(TR['32first'][0].point, 2)}. By the end it differed by ${pct(Q['32first'].relative_final_rms.point)}, and only ${pct(Q['32first'].agreement.point)} of tokens matched. Applying the gate every round makes it worse. Most of the growth is in the last rounds, when the state commits to words. But the judges scored those texts as equally fluent: different text is not worse text.`);
  const t1 = TR['32first'], t2 = TR['32every'];
  const labels = t1.map((_, i) => ((i + 1) % 4 === 0 || i === 0 ? String(i + 1) : ''));
  s.addChart(pres.charts.LINE, [
    { name: 'Changed in round 1 only', labels, values: t1.map((v) => 100 * v.point) },
    { name: 'Changed every round', labels, values: t2.map((v) => 100 * v.point) },
  ], { x: X0, y: 1.7, w: 7.4, h: 4.9, chartColors: [BLUE, ORANGE2], lineSize: 2.5, lineDataSymbol: 'none',
    valAxisLogScaleBase: 10, valAxisTitle: 'Latent error vs exact (%)', showValAxisTitle: true, catAxisTitle: 'Denoising round (of 32)', showCatAxisTitle: true,
    valAxisLabelFontFace: FONT, catAxisLabelFontFace: FONT, valAxisLabelFontSize: 11, catAxisLabelFontSize: 11, valAxisTitleFontSize: 12, catAxisTitleFontSize: 12,
    valAxisLabelColor: MUTED, catAxisLabelColor: MUTED, valGridLine: { color: 'E3E6E9', size: 0.5 }, catGridLine: { style: 'none' },
    showLegend: true, legendPos: 'b', legendFontFace: FONT, legendFontSize: 12, valAxisLabelFormatCode: '0.##' });
  const sx = 8.4;
  s.addText([{ text: `${pct(TR['32first'][0].point, 2)} → ${pct(Q['32first'].relative_final_rms.point)}`, options: { fontSize: 32, bold: true, color: BLUE, breakLine: true } },
    { text: 'latent error after round 1 → after round 32, from one change', options: { fontSize: 14, color: INK } }], { x: sx, y: 1.9, w: 4.3, h: 1.5, fontFace: FONT, margin: 0, valign: 'top', isTextBox: true });
  s.addText([{ text: `${pct(Q['32first'].agreement.point)} / ${pct(Q['32every'].agreement.point)}`, options: { fontSize: 32, bold: true, color: ORANGE, breakLine: true } },
    { text: 'tokens matching exact (round 1 only / every round)', options: { fontSize: 14, color: INK } }], { x: sx, y: 3.55, w: 4.3, h: 1.4, fontFace: FONT, margin: 0, valign: 'top', isTextBox: true });
  s.addText([{ text: `${Q['32every'].ppl_ratio.point.toFixed(2)} / ${QQ['32every'].ppl_ratio.point.toFixed(2)}`, options: { fontSize: 32, bold: true, color: INK, breakLine: true } },
    { text: 'perplexity ratio, every round (GPT-2 / Qwen); both intervals include 1.00', options: { fontSize: 14, color: INK } }], { x: sx, y: 5.1, w: 4.3, h: 1.5, fontFace: FONT, margin: 0, valign: 'top', isTextBox: true });
}

// ---------------------------------------------------------------- 9 timing
{
  const s = content('4 · Key findings', 'Timing matters: late rounds tolerate the cheap gate',
    `About 55 seconds. Since most of the damage happens late, I asked whether the client can skip the gate only in the last eight rounds. I fixed the pass rule before generating 32 fresh seeds. It passed: ${pct(HOLD.agreement.point, 1)} of tokens matched, and both judges measured about 1.3 percent higher perplexity, far inside the 10 percent limit. But in block 1 alone, that saves only 8 of 128 block-1 exchanges. To matter, it has to work in all twelve blocks.`);
  table(s, ['Block-1 quadratic used in', 'Seeds', 'Tokens matching', 'GPT-2 PPL ratio', 'Qwen PPL ratio', 'Pass rule'], [
    ['Round 1 only', '64', pct(Q['32first'].agreement.point, 1), r3(Q['32first'].ppl_ratio), r3(QQ['32first'].ppl_ratio), 'not prespecified'],
    ['All 32 rounds', '64', pct(Q['32every'].agreement.point, 1), r3(Q['32every'].ppl_ratio), r3(QQ['32every'].ppl_ratio), 'not prespecified'],
    ['Rounds 25–32 only', '32 fresh', pct(HOLD.agreement.point, 1), r3(HOLD.ppl_ratios.gpt), r3(HOLD.ppl_ratios.qwen), HOLD.passed_all ? 'pass' : 'fail'],
  ], { colW: [2.6, 1.3, 1.8, 2.4, 2.4, 1.6], size: 14, hl: [3] });
  note(s, 'Ratios are perplexity relative to exact ELF-B on the same seeds, with 95% intervals. 32 rounds, 1,024 tokens.', 4.05, { color: MUTED, size: 13 });
  box(s, X0, 4.7, W, 1.3, { fill: SAND, line: null, title: 'But block 1 alone saves only 8 of 128 block-1 exchanges', titleColor: INK, body: 'The question that matters: does the result survive when the gate changes in all twelve blocks?', size: 15 });
}

// ---------------------------------------------------------------- 10 per-block fits
{
  const s = content('4 · Key findings', 'Each block needs its own fitted gate',
    'About 50 seconds. Each block sees a different input range, up to more than 100 in the last block. The block-1 quadratic reused elsewhere is worse than 100 percent error in most later blocks. Plain Chebyshev interpolation wastes accuracy because the inputs are heavy-tailed. Weighting the fit by how much each value matters, b squared, and keeping the polynomial bounded gives degree 15 between about 1 and 9 percent error in every block.');
  const get = (kind, deg) => [...Array(12).keys()].map((b) => 100 * FITS.find((r) => r.kind === kind && r.degree === deg && r.block === b).gate_err);
  const labels = [...Array(12).keys()].map((b) => String(b + 1));
  s.addChart(pres.charts.LINE, [
    { name: 'Block-1 quadratic, reused', labels, values: get('quad_fixed', 2) },
    { name: 'Chebyshev interpolation, degree 15', labels, values: get('cheb', 15) },
    { name: 'Weighted fit, degree 7', labels, values: get('wlsr', 7) },
    { name: 'Weighted fit, degree 15', labels, values: get('wlsr', 15) },
  ], { x: X0, y: 1.7, w: 8.2, h: 4.95, chartColors: ['9AA4AE', ORANGE2, '7FA3CF', BLUE], lineSize: 2.5, lineDataSymbol: 'circle', lineDataSymbolSize: 6,
    valAxisLogScaleBase: 10, valAxisTitle: 'Gate error on held-out seed (%)', showValAxisTitle: true, catAxisTitle: 'Transformer block', showCatAxisTitle: true,
    valAxisLabelFontFace: FONT, catAxisLabelFontFace: FONT, valAxisLabelFontSize: 11, catAxisLabelFontSize: 11, valAxisTitleFontSize: 12, catAxisTitleFontSize: 12,
    valAxisLabelColor: MUTED, catAxisLabelColor: MUTED, valGridLine: { color: 'E3E6E9', size: 0.5 }, catGridLine: { style: 'none' },
    showLegend: true, legendPos: 'b', legendFontFace: FONT, legendFontSize: 11, valAxisLabelFormatCode: '0.#' });
  const w15 = get('wlsr', 15), q2 = get('quad_fixed', 2), c15 = get('cheb', 15);
  box(s, 9.1, 1.8, 3.6, 1.45, { title: `${Math.min(...q2).toFixed(0)}–${Math.max(...q2).toFixed(0)}%`, line: null, fill: CARD, titleColor: '5A6573', body: 'block-1 quadratic reused in other blocks', size: 14 });
  box(s, 9.1, 3.4, 3.6, 1.45, { title: `${Math.min(...c15).toFixed(0)}–${Math.max(...c15).toFixed(0)}%`, line: null, fill: CARD, titleColor: ORANGE, body: 'uniform Chebyshev interpolation, degree 15', size: 14 });
  box(s, 9.1, 5.0, 3.6, 1.45, { title: `${Math.min(...w15).toFixed(1)}–${Math.max(...w15).toFixed(1)}%`, line: null, fill: CARD, titleColor: BLUE, body: 'b²-weighted fit, degree 15', size: 14 });
}

// ---------------------------------------------------------------- 11 all blocks
{
  const s = content('4 · Key findings', 'All twelve blocks: rare large inputs decide',
    `About 90 seconds. To matter, the server gate has to work in all twelve blocks, so I ran four prespecified tests on fresh seeds. Test 1 failed for a reason worth knowing: my calibration sampled every 16th position and skipped the twelve conditioning tokens at the start of the sequence. Their gate inputs reach ${AB.v1 ? '1.56' : ''} times the fitted interval, and a degree-15 polynomial explodes there; the server cannot clip under encryption. Covering them in test 2 fixed the range but made the polynomial less accurate on ordinary positions, and nothing passed. Test 3 found that degree 15 in all blocks for the last eight rounds passes. Test 4 lets the client compute those twelve positions exactly, which costs no extra exchange because the client already sees them for attention. ` + (best ? `The cheapest passing schedule saves ${EX - best.x.exchanges} of ${EX} exchanges per generation.` : ''));
  const lines = [
    'Test 1: calibration skipped the 12 conditioning tokens; their inputs reached 1.56× the range; every arm failed.',
    'Test 2: covering them kept inputs in range but cost accuracy elsewhere; no arm passed.',
  ];
  if (AB.v3) lines.push(`Test 3: degree 15 in the last 8 rounds ${AB.v3.arms.p15_late.passed_all ? 'passed' : 'failed'}; from round 17 it ${AB.v3.arms.p15_last16.passed_all ? 'passed' : 'failed'}.`);
  if (AB.v4) lines.push(`Test 4: the client computes the 12 conditioning positions exactly (no extra exchange) and the polynomial fits content only; degree 7 late ${AB.v4.arms.s7_late.passed_all ? 'now passes' : 'still fails'}.`);
  box(s, X0, 1.7, 4.1, 3.9, { title: 'What decided the outcome', line: ORANGE2, titleColor: ORANGE, size: 13, body: lines });
  const show = ALL.filter((r) => r.v !== 'v1');
  const rows = show.map((r) => [r.v.slice(1), ARMLAB[r.a], r.x.exchanges.toLocaleString('en-US'), r2(r.x.ppl_ratio.gpt) + ' (≤' + r.x.ppl_ratio.gpt.ci95[1].toFixed(2) + ')', r2(r.x.ppl_ratio.qwen) + ' (≤' + r.x.ppl_ratio.qwen.ci95[1].toFixed(2) + ')', r.x.passed_all ? 'pass' : 'fail']);
  table(s, ['Test', 'Server gate in all 12 blocks', 'Exchanges', 'GPT-2 ratio', 'Qwen ratio', 'Rule'], rows,
    { x: 4.95, y: 1.7, w: 7.75, colW: [0.6, 2.75, 1.1, 1.25, 1.25, 0.8], size: 11, rowH: 0.42, hl: show.map((r, k) => (r.x.passed_all ? k + 1 : -1)).filter((k) => k > 0) });
  s.addText(`Exact ELF-B: ${EX.toLocaleString('en-US')} exchanges per generation. Ratios are perplexity vs exact (upper 95% bound). Rule: both upper bounds ≤ 1.10 and entropy drop ≤ 0.10 nats.`, { x: 4.95, y: 6.35, w: 7.75, h: 0.55, fontFace: FONT, fontSize: 11, color: MUTED, margin: 0, valign: 'top', isTextBox: true });
}

// ---------------------------------------------------------------- 12 answers
{
  const s = content('5 · Conclusions', 'Answers to the two questions',
    'About 55 seconds. Question 1: per block, the server can take the gate and save one of four exchanges. In the full model the server gate works only in the last eight rounds, which saves 96 of 1,584 exchanges; every design that used it in all 32 rounds failed. And the fit has to respect the rare large activations. Question 2: yes, errors compound, mostly in the late rounds. But fidelity and quality are different: diverged samples scored as well as the originals. Limits: quality is measured in plaintext simulation, encrypted runs are single blocks with four positions and client-side attention, and the judges are automatic.');
  box(s, X0, 1.8, 5.85, 3.1, { title: 'Q1 · Minimum client assistance', line: BLUE, size: 17, body: [
    'Per block: 4 → 3 exchanges with a server gate (−40% bytes for the quadratic).',
    best ? `All 12 blocks: the server gate passes in rounds 25–32 only; ${EX.toLocaleString('en-US')} → ${best.x.exchanges.toLocaleString('en-US')} exchanges per generation.` : 'Whole model: no all-block schedule passed; the late block-1 schedule did.',
    'Every-round replacement failed in every design.',
    'Rare large activations decide which fits work.'] });
  box(s, 6.85, 1.8, 5.85, 3.1, { title: 'Q2 · Does error compound?', line: ORANGE2, titleColor: ORANGE, size: 17, body: [
    `Yes: one first-round change → ${pct(Q['32first'].relative_final_rms.point)} final latent error.`,
    'Growth concentrates in the last rounds.',
    'But fidelity ≠ quality: judges scored diverged text as equally fluent.'] });
  box(s, X0, 5.3, W, 1.25, { fill: SAND, line: null, title: 'Limitations', titleColor: INK, size: 14, body: 'Quality from plaintext simulation; encrypted runs cover one block, 4 positions, client-side attention; unconditional samples, automatic judges; one calibration trajectory.' });
}

// ---------------------------------------------------------------- 13 future
{
  const s = content('5 · Future directions', 'What this opens up',
    'About 45 seconds. Four directions. First, test private prompts, scoring relevance and human preference, not just fluency. Second, a full encrypted ELF pass on GPU with attention on the server and many positions per ciphertext, to turn projected savings into measured latency. Third, range safety: the failure in the all-block test and the failed polynomial GELU in my masked-diffusion student both came from rare large activations, so training with a range penalty might make cheap gates usable in more rounds. Fourth, a new question: judges accept diverged samples, so should an encrypted diffusion model aim for the right distribution rather than the exact sample, and how could a client check that?');
  const items = [
    ['Private prompts', 'Prefix continuation scored for relevance and blinded human preference.'],
    ['Full encrypted ELF pass', 'Attention on the server, many positions per ciphertext, GPU latency at 64–256 tokens.'],
    ['Range-safe training', 'Penalize rare large activations so cheap gates work in more rounds and blocks.'],
    ['New question', 'Judges accept diverged samples: can an encrypted DLM target distributional, not sample-level, fidelity?'],
  ];
  items.forEach(([t, b], i) => box(s, X0 + (i % 2) * 6.15, 1.85 + Math.floor(i / 2) * 2.2, 5.95, 1.9, { title: t, line: i === 3 ? ORANGE2 : BLUE, titleColor: i === 3 ? ORANGE : BLUE, body: b, size: 18 }));
}

// ---------------------------------------------------------------- 14 questions
{
  const s = pres.addSlide(); s.background = { color: INK };
  s.addText('Questions?', { x: X0, y: 2.9, w: W, h: 1.0, fontFace: FONT, fontSize: 44, bold: true, color: 'FFFFFF', margin: 0, isTextBox: true });
  s.addText('Report, code, generated texts and frozen test protocols: Reproduction.zip', { x: X0, y: 4.0, w: W, h: 0.4, fontFace: FONT, fontSize: 15, color: 'D5DAE0', margin: 0, isTextBox: true });
  s.addText('Jenna Zhao', { x: X0, y: 6.6, w: W, h: 0.3, fontFace: FONT, fontSize: 12, color: '9AA4AE', margin: 0, isTextBox: true });
  s.addNotes('Restate: the client can step back where the error is tolerated, and the hard part is the rare large activations. Then take questions. Backup slide: full encrypted generation with a masked-diffusion student.');
}

// ---------------------------------------------------------------- 15 backup
{
  const s = content('Backup · Stretch goal', 'Full encrypted generation with a masked-diffusion student',
    'Backup for Q&A. The proposal listed full encrypted generation with a small model and short outputs as a stretch goal. I reached it for a different diffusion model, a 110M masked-diffusion student distilled from MDLM. The whole denoising pass runs on the server on four GPUs, with no client step inside a pass. All committed tokens matched the plaintext run. It is slow, about 12 minutes per pass, and masked models commit tokens between passes, so this does not answer the ELF question.');
  table(s, ['Measure', 'Value'], [
    ['Model', 'MDLM-OWT student, ~110M parameters, squared attention, exact LayerNorm'],
    ['Encrypted on the server', 'Embedding, every matrix product, LayerNorm (reciprocal sqrt), attention, GELU, bootstraps'],
    ['Run', `${MD.L} positions, ${MD.steps} passes, 50% infill, 4 GPUs (OpenFHE + FIDESlib)`],
    ['Time', `${MD.s_per_pass.toFixed(0)} s per pass`],
    ['Fidelity', `tokens identical to plaintext; max logit error ${MD.logit_max_abs_err.toFixed(3)}; max KL ${MD.kl_to_plain_max.toExponential(1)}`],
    ['Recovered source tokens', `${Math.round(MD.sample.infill_matches_original * MD.sample.n_masked)} of ${MD.sample.n_masked} masked`],
  ], { colW: [3.2, 8.9], size: 14 });
}

const out = path.join(D, 'Project Presentation.pptx');
pres.writeFile({ fileName: out }).then(() => console.log('wrote', out));
