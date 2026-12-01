// Build results/course_review/Project Presentation.pptx in the proposal deck's plain style.
// Run from the repo root: NODE_PATH=<dir with pptxgenjs> node scripts/course_review/build_slides.js
const fs = require('fs');
const path = require('path');
const pptxgen = require('pptxgenjs');

const D = process.env.RESULTS || 'results/course_review';
const J = (n) => JSON.parse(fs.readFileSync(path.join(D, n), 'utf8'));
const F = J('findings.json'), HOLD = J('holdout_decision.json'), AB = J('allblock_decision.json');
const QW = J('elf_quality_qwen.json').summary, FITS = J('gate_fits_v2.json').rows;
const DIAG1 = J('range_diagnostic.json').results;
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
const INK = '171717', BLUE = '254B69', ORANGE = '303030', ORANGE2 = '666666', MUTED = '555555';
const GREY_LINE = '9B9B9B';
const BG = 'FFFFFF', CARD = 'FFFFFF', BLUEFILL = 'FFFFFF', ORFILL = 'FFFFFF', SAND = 'FFFFFF';
const FONT = 'Arial';
const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5 in, as in the proposal
pres.author = 'Jenna Zhao';
pres.title = 'Client-Assisted Encrypted Inference for Diffusion Language Models';
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
const X0 = 0.6, W = 12.1;

function content(kicker, title, notes) {
  const s = pres.addSlide();
  s.background = { color: BG };
  s.addText(title, { x: X0, y: 0.52, w: W, h: 0.93, fontFace: FONT, fontSize: 30, bold: true, color: INK, margin: 0, valign: 'top', isTextBox: true });
  s.addText(`${n_slide}`, { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 10, color: MUTED, align: 'right', margin: 0, isTextBox: true });
  n_slide += 1;
  if (notes) s.addNotes(notes);
  return s;
}
let n_slide = 2;
function box(s, x, y, w, h, { fill = CARD, line = BLUE, dash = undefined, title, titleColor, body, size = 15, bodyColor = INK, gap = 2 } = {}) {
  s.addShape(pres.shapes.LINE, { x: x + 0.2, y: y + .02, w: w - .4, h: 0, line: { color: '9B9B9B', width: .7 } });
  const parts = [];
  if (title) parts.push({ text: title, options: { bold: true, color: titleColor || line || INK, fontSize: size + 1, breakLine: true } });
  if (body) (Array.isArray(body) ? body : [body]).forEach((b, i, arr) => parts.push({ text: b, options: { color: bodyColor, fontSize: size, breakLine: i < arr.length - 1, paraSpaceBefore: i === 0 ? (title ? 4 : 0) : gap } }));
  s.addText(parts, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: h - 0.24, fontFace: FONT, valign: 'top', margin: 0, isTextBox: true });
}
function table(s, head, rows, { x = X0, y = 1.75, w = W, colW, size = 14, hl = [], rowH = 0.48 } = {}) {
  const noRule = { type: 'none' };
  const rule = (pt) => ({ type: 'solid', pt, color: '383838' });
  const numeric = head.map((_, j) => rows.filter(r => /^[+−–-]?[0-9]/.test(String(r[j]))).length > rows.length / 2);
  const cell = (value, i, j) => ({ text: String(value), options: {
    fontFace: FONT, fontSize: size, color: INK, bold: i === 0 || (hl.includes(i) && j === 0),
    align: numeric[j] ? 'right' : 'left', valign: 'middle', margin: [4, 7, 4, 7],
    border: [i === 0 ? rule(1.2) : noRule, noRule,
             i === 0 ? rule(.7) : i === rows.length ? rule(1.1) : noRule, noRule]
  } });
  const data = [head, ...rows].map((r, i) => r.map((t, j) => cell(t, i, j)));
  s.addTable(data, { x, y, w, colW, border: noRule, rowH });

}
function note(s, text, y, { color = INK, size = 16, bold = false, h = 0.6 } = {}) {
  s.addText(text, { x: X0, y, w: W, h, fontFace: FONT, fontSize: size, color, bold, margin: 0, valign: 'top', isTextBox: true });
}

// ---------------------------------------------------------------- 1 title
{
  const s = pres.addSlide(); s.background = { color: BG };
  s.addText('Client-Assisted Encrypted Inference for Diffusion Language Models', { x: X0, y: 2.45, w: 11.5, h: 1.6, fontFace: FONT, fontSize: 40, bold: true, color: INK, margin: 0, valign: 'top', isTextBox: true });
  s.addText('How much must the client help, and does the approximation error compound across rounds?', { x: X0, y: 4.15, w: 11.5, h: 0.5, fontFace: FONT, fontSize: 18, color: MUTED, margin: 0, isTextBox: true });
  s.addText('Jenna Zhao · University of Notre Dame · December 1, 2026', { x: X0, y: 6.6, w: W, h: 0.3, fontFace: FONT, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
  s.addNotes('About 15 seconds. In September I proposed running a diffusion language model on encrypted text and measuring how little the user\'s device has to help. This talk reports what worked, what broke, and what that says about the two questions I asked.');
}

// ---------------------------------------------------------------- 2 problem
{
  const s = content('1 · What problem are we solving?', 'Client assistance for encrypted nonlinear operations',
    'About 50 seconds. With homomorphic encryption the server computes on ciphertexts and never sees the prompt. Matrix products with public weights are cheap. Nonlinear functions are not. At each one there are two options. The server can evaluate a polynomial: everything stays encrypted, but it costs multiplicative depth and accuracy. Or the server sends the value back to the client, who decrypts, computes the exact function, re-encrypts, and returns it: exact, but a round trip. The goal is the least client help that still gives good text.');
  box(s, X0, 1.85, 5.85, 2.0, { title: 'Approximate on the server', line: BLUE, size: 18, body: ['Enc(h) → polynomial p(h) → Enc(p(h))', 'Stays encrypted. Costs multiplicative depth and some accuracy.'] });
  box(s, 6.85, 1.85, 5.85, 2.0, { title: 'Hand it to the client', line: ORANGE2, titleColor: ORANGE, size: 18, body: ['Enc(h) → decrypt, exact f, re-encrypt → Enc(f(h))', 'Exact. Costs a round trip and client compute.'] });
  box(s, X0, 4.2, W, 1.25, { fill: SAND, line: null, title: 'Setting', titleColor: INK, size: 17, body: 'Semi-honest server, public model weights. The client holds the CKKS secret key. The server computes every linear layer on ciphertexts.' });
  note(s, 'Goal: as little client involvement as possible, while the text stays good.', 5.85, { bold: true, size: 18 });
}

// ---------------------------------------------------------------- 3 DLM question
{
  const s = content('1 · What problem are we solving?', 'Why ELF-B can isolate gate approximation error',
    'About 45 seconds. A diffusion language model starts from noise and denoises the whole sequence K times. Each pass reads the state the previous pass wrote. That gives the two questions from my proposal. First, what is the minimum client help that still gives useful text? Second, does an error that is harmless in one pass build up over K passes? I use ELF-B, a continuous diffusion model, because it makes no discrete decision between rounds, so nothing forces the client into the loop between passes.');
  const ys = 1.95; const items = ['noise', 'Denoise', 'state', 'Denoise', '···', 'Denoise', 'text'];
  let x = X0;
  items.forEach((t) => {
    if (x > X0) s.addText('→', { x: x-.3, y: ys+.01, w:.3, h:.58, fontFace: FONT, fontSize: 13, color: MUTED, align: 'center', valign: 'middle', margin: 0 });
    const isD = t === 'Denoise'; const w = isD ? 1.6 : (t === '···' ? 0.7 : 1.25);
    if (t === '···') s.addText(t, { x, y: ys, w, h: 0.6, fontFace: FONT, fontSize: 18, color: MUTED, align: 'center', margin: 0, isTextBox: true });
    else { s.addShape(pres.shapes.RECTANGLE, { x, y: ys, w, h: 0.6, fill: { color: isD ? BLUE : CARD }, line: { color: isD ? BLUE : '9AA4AE', width: 1 }, rectRadius: 0.08 });
      s.addText(t, { x, y: ys, w, h: 0.6, fontFace: FONT, fontSize: 15, bold: isD, color: isD ? 'FFFFFF' : INK, align: 'center', valign: 'middle', margin: 0, isTextBox: true }); }
    x += w + 0.3;
  });
  box(s, X0, 3.0, 5.85, 1.75, { title: 'Question 1', line: BLUE, body: 'What is the minimum client assistance that keeps generation useful while the server sees only ciphertexts?', size: 18 });
  box(s, 6.85, 3.0, 5.85, 1.75, { title: 'Question 2', line: ORANGE2, titleColor: ORANGE, body: 'Does an error that is tolerable in one pass compound across the K rounds?', size: 18 });
  note(s, 'ELF-B (105M parameters) updates continuous embeddings and picks tokens only at the end, so a gate error can be traced across all 12 blocks and 32 rounds.', 5.2, { color: INK, size: 17, h: 1.05 });
}

// ---------------------------------------------------------------- 4 prior work
{
  const s = content('2 · How does this relate to prior work?', 'Nonlinear operations in prior private inference systems',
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
  const s = content('3 · Research approach', 'Gate placement and client exchanges per block',
    'About 60 seconds. The server computes every learned matrix product on ciphertexts. The client handles normalization and attention after decryption. The four designs differ only in the feed-forward gate. The client gate is the naive baseline from my proposal: the client computes the nonlinearity. Caching keeps the gate exact but sends less data. The polynomial gates let the server do the gate and the output projection in one request, saving one of four exchanges. Higher degree means lower error but more depth. Every design re-encrypts at each exchange, so no bootstrapping. The per-block fits weight the error by b squared, because SiLU of a is multiplied by b, and a small penalty keeps the polynomial bounded on its interval.');
  table(s, ['Design', 'Who computes SiLU(a)·b', 'Exchanges per block', 'Gate depth'], [
    ['Client gate (naive baseline)', 'Client, exactly', '4', '0'],
    ['Cached branch', 'Client returns SiLU(a); server multiplies by b', '4', '1'],
    ['Quadratic gate', 'Server: (0.5a + c·a²)·b', '3', '2'],
    ['Degree-15 gate', 'Server: per-block Chebyshev-basis fit p(a/B)·b', '3', '5'],
  ], { colW: [3.1, 5.0, 2.0, 2.0], size: 14, y: 1.6 });
  s.addImage({ path: path.join(D, 'protocol.png'), x: 2.65, y: 4.3, w: 8.0, h: 8.0 * 2.8 / 8.2, altText: 'One block: client gate needs four server exchanges, polynomial gate three' });
}

// ---------------------------------------------------------------- 6 setup
{
  const s = content('3 · Evaluation', 'Evaluation data, baselines and quality criteria',
    'About 40 seconds. There is no external dataset: the proposal is about unconditional generation, so I generate 1,024-token texts from the OpenWebText checkpoint. Every comparison is paired. The same seed gives the same noise in both arms, so the only difference is the gate. Quality is perplexity under two independent judges, GPT-2 Large as in the ELF paper and Qwen2.5-1.5B, plus entropy to catch boring text. Before each confirmatory test I wrote down the pass rule.');
  box(s, X0, 1.8, 3.9, 3.6, { title: 'Data', line: BLUE, size: 16, body: ['ELF-B trained on OpenWebText', 'Generated 1,024-token texts, 8 or 32 rounds', 'Paired noise: same seed, same draws in every arm', '64 seeds + 5 × 32 fresh seeds'] });
  box(s, 4.7, 1.8, 3.9, 3.6, { title: 'Cost', line: ORANGE2, titleColor: ORANGE, size: 16, body: ['Client exchanges', 'Ciphertext bytes, both directions', 'Server and client time', 'Multiplicative levels; bootstraps', 'Baseline: client gate'] });
  box(s, 8.8, 1.8, 3.9, 3.6, { title: 'Quality', line: BLUE, size: 16, body: ['Perplexity ratio to exact ELF under GPT-2 Large and Qwen2.5-1.5B', 'Unigram entropy, repeats', 'Latent error, token agreement'] });
  note(s, 'Pass rule, fixed before each test: both judges’ upper 95% bound on the perplexity ratio ≤\u00a01.10, and the lower 95% bound on entropy change ≥ −0.10\u00a0nats.', 5.75, { bold: true, size: 16 });
}

// ---------------------------------------------------------------- 7 encrypted block
{
  const s = content('4 · Key findings', 'Communication, latency and error for one encrypted block',
    `About 65 seconds. This is a real CKKS run of the first trained ELF block: separate client and server processes, the server never holds the secret key, four positions, three inputs. Moving the gate to the server as a quadratic drops one exchange and cuts the traffic by 40 percent. Encryption itself adds almost no error. The error comes from the polynomial. Degree 15 brings the function error down to about ${pct(P15.plain, 1)}, but it needs seven levels, so a ring twice as large and bigger ciphertexts. Fewer exchanges, but not free.`);
  const m = (a, k) => hw[a][k].median;
  table(s, ['Design', 'Ring', 'Exchanges', 'Payload', 'Server time', 'Error vs exact block'], [
    ['Client gate', '8,192', '4', m('exact', 'mib').toFixed(2) + ' MiB', m('exact', 'server_s').toFixed(0) + ' s', pct(m('exact', 'total_relative_error'), 3)],
    ['Cached branch', '8,192', '4', m('cached', 'mib').toFixed(2) + ' MiB', m('cached', 'server_s').toFixed(0) + ' s', pct(m('cached', 'total_relative_error'), 3)],
    ['Quadratic gate', '8,192', '3', m('quadratic', 'mib').toFixed(2) + ' MiB', m('quadratic', 'server_s').toFixed(0) + ' s', pct(m('quadratic', 'total_relative_error'), 1)],
    ['Client gate', '16,384', String(E16.visits), E16.mib.toFixed(2) + ' MiB', E16.server.toFixed(0) + ' s', pct(E16.total, 3)],
    ['Degree-15 gate', '16,384', String(P15.visits), P15.mib.toFixed(2) + ' MiB', P15.server.toFixed(0) + ' s', pct(P15.total, 1)],
  ], { colW: [2.6, 1.3, 1.5, 2.1, 2.0, 2.6], size: 15, hl: [3, 5] });
  note(s, `Degree 15 needs a larger ring: ${(P15.mib / m('quadratic', 'mib')).toFixed(1)}× the quadratic's traffic, but ${pct(1-P15.mib/E16.mib)} less than the client gate at the same ring.`, 5.16, { size: 16, h: 0.6 });
  note(s, 'First block, four content positions, medians over 3 inputs.', 6.3, { color: MUTED, size: 12 });
}

// ---------------------------------------------------------------- 8 compounding
{
  const s = content('4 · Key findings', 'Propagation of a block-1 gate error over 32 rounds',
    `About 65 seconds. This answers question 2. I changed the gate in block 1 only in the first of 32 rounds and then switched back. After that round the latent state differed by ${pct(TR['32first'][0].point, 2)}. By the end it differed by ${pct(Q['32first'].relative_final_rms.point)}, and only ${pct(Q['32first'].agreement.point)} of tokens matched. Applying the gate every round makes it worse. Most of the growth is in the last rounds, when the state commits to words. Both perplexity intervals include the exact-model value for the every-round block-1 test.`);
  s.addImage({ path: path.join(D, 'slide_error_growth.png'), x: X0, y: 1.7, w: 7.4, h: 4.9, altText: 'Latent error vs exact over 32 denoising rounds, block-1 quadratic in round 1 only and in every round, log scale' });
  box(s, 8.4, 1.9, 4.3, 4.4, { line: null, size: 16, gap: 12, body: [
    `One change in round 1: latent error ${pct(TR['32first'][0].point, 2)} → ${pct(Q['32first'].relative_final_rms.point)} by round 32.`,
    `Tokens matching exact: ${pct(Q['32first'].agreement.point)} (round 1 only), ${pct(Q['32every'].agreement.point)} (every round).`,
    'Most of the growth is in the last rounds.',
    `Perplexity ratio, every round: ${Q['32every'].ppl_ratio.point.toFixed(2)} (GPT-2), ${QQ['32every'].ppl_ratio.point.toFixed(2)} (Qwen); not significant.`] });
}

// ---------------------------------------------------------------- 9 timing
{
  const s = content('4 · Key findings', 'Text quality by timing of the block-1 substitution',
    `About 55 seconds. Since most of the damage happens late, I asked whether the client can skip the gate only in the last eight rounds. I fixed the pass rule before generating 32 fresh seeds. It passed: ${pct(HOLD.agreement.point, 1)} of tokens matched, and both judges measured about 1.3 percent higher perplexity, far inside the 10 percent limit. But in block 1 alone, that saves only 8 of 128 block-1 exchanges. To matter, it has to work in all twelve blocks.`);
  table(s, ['Block-1 quadratic used in', 'Tokens matching', 'GPT-2 PPL ratio', 'Qwen PPL ratio'], [
    ['Round 1 only', pct(Q['32first'].agreement.point, 1), r3(Q['32first'].ppl_ratio), r3(QQ['32first'].ppl_ratio)],
    ['All 32 rounds', pct(Q['32every'].agreement.point, 1), r3(Q['32every'].ppl_ratio), r3(QQ['32every'].ppl_ratio)],
    ['Rounds 25–32 only', pct(HOLD.agreement.point, 1), r3(HOLD.ppl_ratios.gpt), r3(HOLD.ppl_ratios.qwen)],
  ], { colW: [3.4, 2.4, 3.15, 3.15], size: 15, hl: [3] });
  note(s, 'Perplexity relative to exact ELF-B on the same seeds, with 95% intervals. The rounds 25–32 schedule passed a prespecified test on 32 fresh seeds.', 4.1, { color: MUTED, size: 13 });
  note(s, 'But in block 1 alone this saves only 8 of 128 exchanges. Does it hold when all twelve blocks change?', 5.0, { size: 17 });
}

// ---------------------------------------------------------------- 10 per-block fits
{
  const s = content('4 · Key findings', 'Held-out polynomial approximation error by block',
    'About 50 seconds. Each block sees a different input range, up to more than 100 in the last block. The block-1 quadratic reused elsewhere is worse than 100 percent error in four blocks. Plain Chebyshev interpolation wastes accuracy because the inputs are heavy-tailed. Weighting the fit by how much each value matters, b squared, and keeping the polynomial bounded gives degree 15 between about 1 and 9 percent error in every block.');
  const get = (kind, deg) => [...Array(12).keys()].map((b) => 100 * FITS.find((r) => r.kind === kind && r.degree === deg && r.block === b).gate_err);
  s.addImage({ path: path.join(D, 'slide_gate_fits.png'), x: X0, y: 1.7, w: 8.2, h: 4.95, altText: 'Held-out gate error by transformer block for four polynomial fits, log scale' });
  const w15 = get('wlsr', 15), q2 = get('quad_fixed', 2), c15 = get('cheb', 15);
  box(s, 9.1, 1.9, 3.6, 4.4, { line: null, size: 16, gap: 12, body: [
    `Block-1 quadratic reused: ${Math.min(...q2).toFixed(0)}–${Math.max(...q2).toFixed(0)}% error.`,
    `Chebyshev interpolation, degree 15: ${Math.min(...c15).toFixed(0)}–${Math.max(...c15).toFixed(0)}%.`,
    `b²-weighted fit, degree 15: ${Math.min(...w15).toFixed(1)}–${Math.max(...w15).toFixed(1)}%.`] });
}

// ---------------------------------------------------------------- 11 all blocks
{
  const s = content('4 · Key findings', 'All-block quality depends on timing and calibration',
    `About 75 seconds. I ran four prespecified tests on fresh seeds with the gate replaced in all twelve blocks. Test 1 failed because my calibration sampled only one of the twelve conditioning tokens. Their gate inputs reach ${AB.v1 ? '1.56' : ''} times the fitted interval, and a degree-15 polynomial explodes there; the server cannot clip under encryption. Covering them in test 2 fixed the range but made the polynomial less accurate on ordinary positions, and nothing passed. Test 3 found that degree 15 in all blocks for the last eight rounds passes. Test 4 lets the client compute those twelve positions exactly, which costs no extra exchange because the client already sees them for attention. ` + (best ? `The lowest exchange count among passing schedules saves ${EX - best.x.exchanges} of ${EX} exchanges per generation.` : ''));
  const lines = [
    'Test 1: calibration missed the conditioning tokens; all failed (not shown).',
    'Test 2: calibration covers them; none passed.',
  ];
  if (AB.v3) lines.push(`Test 3: degree 15 late ${AB.v3.arms.p15_late.passed_all ? 'passed' : 'failed'}.`);
  if (AB.v4) lines.push(`Test 4 (split): the client computes the 12 conditioning positions; degree 7 late ${AB.v4.arms.s7_late.passed_all ? 'now passes' : 'still fails'}.`);
  box(s, X0, 1.7, 4.1, 3.9, { line: null, size: 15, gap: 12, body: lines });
  const show = ALL.filter((r) => r.v !== 'v1');
  const rows = show.map((r) => [r.v.slice(1), ARMLAB[r.a], r.x.exchanges.toLocaleString('en-US'), r2(r.x.ppl_ratio.gpt) + ' (≤' + r.x.ppl_ratio.gpt.ci95[1].toFixed(2) + ')', r2(r.x.ppl_ratio.qwen) + ' (≤' + r.x.ppl_ratio.qwen.ci95[1].toFixed(2) + ')', r.x.passed_all ? 'pass' : 'fail']);
  table(s, ['Test', 'Server gate in all 12 blocks', 'Exchanges', 'GPT-2 ratio', 'Qwen ratio', 'Rule'], rows,
    { x: 4.95, y: 1.7, w: 7.75, colW: [0.6, 2.75, 1.1, 1.25, 1.25, 0.8], size: 11, rowH: 0.42, hl: show.map((r, k) => (r.x.passed_all ? k + 1 : -1)).filter((k) => k > 0) });
  s.addText(`Exact ELF-B: ${EX.toLocaleString('en-US')} exchanges per generation. Perplexity ratio vs exact (upper 95% bound in parentheses).`, { x: 4.95, y: 6.35, w: 7.75, h: 0.55, fontFace: FONT, fontSize: 11, color: MUTED, margin: 0, valign: 'top', isTextBox: true });
}

// ---------------------------------------------------------------- 12 discussion: AR vs diffusion
{
  const s = content('Discussion', 'Why diffusion differs from an autoregressive transformer',
    'About 35 seconds. In an autoregressive model, choosing a discrete token at every step rounds away small approximation errors, so prior systems only needed each pass to be accurate enough. The KV cache is the exception, since it is reused. ELF carries a continuous state from round to round, so nothing rounds the error away and it grows. That is why a gate that is about one percent accurate per pass can still fail over 32 rounds, and why the safe place to approximate is late.');
  table(s, ['', 'Autoregressive transformer', 'Continuous diffusion (ELF-B)'], [
    ['Passes', 'One per token, over the prefix', `${32} passes, each over the whole sequence`],
    ['Carried between steps', 'A sampled token (discrete)', 'A continuous latent state'],
    ['Approximation error', 'Mostly removed when the token is chosen', `Kept and amplified: ${pct(TR['32first'][0].point, 2)} → ${pct(Q['32first'].relative_final_rms.point)}`],
    ['Natural client step', 'Every token (sampling)', 'Only at the final decoder'],
    ['Where approximation is safe', 'About the same at every step', 'Late rounds'],
  ], { colW: [3.1, 4.3, 4.7], size: 16, rowH: 0.62, y: 1.8 });
  note(s, 'Autoregressive: make each pass accurate enough. Diffusion: budget the error over the whole trajectory.', 6.15, { size: 18, bold: true });
}

// ---------------------------------------------------------------- 13 discussion: round trips
{
  const AR = 1024 * 12 * 4;
  const s = content('Discussion', 'Fewer round trips, but errors compound',
    `About 35 seconds. The trade-off runs the other way for communication. With the same four exchanges per block, an autoregressive model needs one pass per token, so about ${AR.toLocaleString('en-US')} sequential exchanges for 1,024 tokens. ELF needs ${EX.toLocaleString('en-US')} in total, about one and a half per token, because each pass handles every position. These are projections from the measured per-block protocol. The price is the compounding error we just saw, which is why the client stays involved early and steps back late.`);
  box(s, X0, 1.85, 5.85, 2.3, { title: 'Autoregressive, 1,024 tokens', line: GREY_LINE, titleColor: INK, size: 18, body: [`≈ ${AR.toLocaleString('en-US')} exchanges`, '1,024 passes × 12 blocks × 4, one after another'] });
  box(s, 6.85, 1.85, 5.85, 2.3, { title: 'ELF-B, 1,024 tokens', line: BLUE, size: 18, body: [`${EX.toLocaleString('en-US')} exchanges (${best ? best.x.exchanges.toLocaleString('en-US') : EX} with the late polynomial)`, '32 rounds × 12 blocks × 4, plus the decoder call'] });
  box(s, X0, 4.3, W, 1.5, { line: null, size: 17, gap: 8, body: [
    'Diffusion buys about 30× fewer round trips with full-sequence passes and an error that compounds across rounds.',
    'Implication: keep the client in the early rounds and at large activations; let the server approximate late.'] });
  note(s, 'Same 4-exchange block protocol in both; projected counts, not measured end to end.', 6.3, { color: MUTED, size: 12 });
}

// ---------------------------------------------------------------- 12 answers
{
  const s = content('5 · Conclusions', 'Client exchanges and error across rounds',
    'About 40 seconds. Question 1: per block, the server can take the gate and save one of four exchanges; in the full model only schedules confined to the last eight rounds passed, saving 96 of 1,584 exchanges, and the fit has to respect the rare large activations. Question 2: yes, errors compound, mostly in the late rounds, although diverged samples still scored as well as the originals.');
  box(s, X0, 1.8, 5.85, 3.6, { title: 'Question 1: minimum client assistance', line: BLUE, size: 17, body: [
    'Per block: 4 → 3 exchanges. Degree 15 cuts block error from 14.8% to 0.9%.',
    best ? `Three late schedules passed. Projected exchanges fell from ${EX.toLocaleString('en-US')} to ${best.x.exchanges.toLocaleString('en-US')} (6%).` : 'Whole model: no all-block schedule passed; the late block-1 schedule did.',
    'Every schedule using the polynomial in all rounds failed.',
    'Degree 7 passed when the client handles the 12 conditioning positions.'] });
  box(s, 6.85, 1.8, 5.85, 3.6, { title: 'Question 2: does error compound?', line: ORANGE2, titleColor: ORANGE, size: 17, body: [
    `Yes: one first-round change → ${pct(Q['32first'].relative_final_rms.point)} final latent error.`,
    'Growth concentrates in the last rounds.',
    'Diverged texts still score as well as the originals.'] });
}

// ---------------------------------------------------------------- 13 future
{
  const s = content('5 · Future directions', 'Earlier gate substitution and lower communication cost',
    'About 45 seconds. Four directions. First, test private prompts, scoring relevance and human preference, not just fluency. Second, a full encrypted ELF pass on GPU with attention on the server and many positions per ciphertext, to turn projected savings into measured latency. Third, range safety: the all-block failures came from rare large activations, so training with a range penalty might make cheap gates usable in more rounds. Fourth, a new question: judges accept diverged samples, so should an encrypted diffusion model aim for the right distribution rather than the exact sample, and how could a client check that?');
  const items = [
    ['Private prompts', 'Prefix continuation scored for relevance and blinded human preference.'],
    ['Communication cost', `Reduce the ${(BIG.public_context_bytes / 2**20).toFixed(0)} MiB public key context and ${P15.mib.toFixed(0)} MiB block payload. Test packing and GPU latency at 64–256 tokens.`],
    ['Range-safe training', 'Penalize rare large activations so cheap gates work in more rounds and blocks.'],
    ['New question', 'Judges accept diverged samples: can an encrypted DLM target distributional, not sample-level, fidelity?'],
  ];
  items.forEach(([t, b], i) => box(s, X0 + (i % 2) * 6.15, 1.85 + Math.floor(i / 2) * 2.2, 5.95, 1.9, { title: t, line: i === 3 ? ORANGE2 : BLUE, titleColor: i === 3 ? ORANGE : BLUE, body: b, size: 18 }));
}

// ---------------------------------------------------------------- 14 questions
{
  const s = pres.addSlide(); s.background = { color: BG };
  s.addText('Questions?', { x: X0, y: 2.9, w: W, h: 1.0, fontFace: FONT, fontSize: 44, bold: true, color: INK, margin: 0, isTextBox: true });
  s.addText('Jenna Zhao', { x: X0, y: 6.6, w: W, h: 0.3, fontFace: FONT, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
  s.addNotes('Restate: the client can step back where the error is tolerated, and the hard part is the rare large activations. Then take questions.');
}

const out = path.join(D, 'Zhao - Project Presentation.pptx');
pres.writeFile({ fileName: out }).then(() => console.log('wrote', out));
