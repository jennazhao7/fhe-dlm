"""Package the source and raw records behind the course report into results/course_review/Reproduction.zip."""
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

repo = Path.cwd()
out = repo / 'results/course_review'
files = {}
for p in sorted((repo / 'scripts/course_review').iterdir()):
    if p.suffix in ('.py', '.md', '.js'):
        files[str(p.relative_to(repo))] = p.read_bytes()
for name in ['runner', 'sampler', 'metrics', 'perturb']:
    p = repo / 'src/fhedlm' / f'{name}.py'
    files[str(p.relative_to(repo))] = p.read_bytes()
records = ['ckks_levels.json', 'elf_ckks_ipc.json', 'elf_ckks_poly15.json', 'packing_check.json', 'replay.json',
           'elf_trajectories.json', 'elf_trajectories_extra.json', 'elf_quality.json', 'elf_quality_qwen.json', 'findings.json',
           'elf_late.json', 'elf_late_gpt.json', 'elf_late_qwen.json', 'holdout_decision.json',
           'gate_fits.json', 'gate_fits_v2.json', 'range_diagnostic.json', 'range_diagnostic_v2.json',
           'elf_allblocks.json', 'elf_allblocks_gpt.json', 'elf_allblocks_qwen.json',
           'elf_allblocks_v2.json', 'elf_allblocks_v2_gpt.json', 'elf_allblocks_v2_qwen.json', 'allblock_decision.json',
           'ancillary_mdlm_encrypted_64.json',
           'elf_state_error.pdf', 'elf_judge_ratios.pdf', 'gate_fits.pdf']
for extra in ['elf_allblocks_v3.json', 'elf_allblocks_v3_gpt.json', 'elf_allblocks_v3_qwen.json',
              'elf_allblocks_v4.json', 'elf_allblocks_v4_gpt.json', 'elf_allblocks_v4_qwen.json',
              'gate_fits_v4.json', 'range_diagnostic_v4.json', 'protocol.pdf']:
    if (out / extra).exists():
        records.append(extra)
for name in records:
    p = out / name
    files[str(p.relative_to(repo))] = p.read_bytes()
files['README.md'] = b'''# Client assistance for encrypted diffusion language models

Start with scripts/course_review/README.md for asset setup and the command for every experiment.
The frozen acceptance rules are scripts/course_review/HOLDOUT.md (block-1 late schedule),
HOLDOUT_ALLBLOCKS.md (all-block test, version 1) and HOLDOUT_ALLBLOCKS_V2.md to _V4.md (versions 2-4).

All ELF records in results/course_review are local measurements:
- elf_ckks_ipc.json, elf_ckks_poly15.json: separate-process encrypted block runs (ring 8,192 and 16,384).
- elf_trajectories*.json, elf_late.json, elf_allblocks*.json: generated texts, token IDs and state errors.
- elf_quality*.json, elf_late_{gpt,qwen}.json, elf_allblocks*_{gpt,qwen}.json: per-text judge scores.
- gate_fits*.json, range_diagnostic*.json: polynomial gate fits and out-of-range diagnostics.
- findings.json, holdout_decision.json, allblock_decision.json: the aggregates quoted in the report.
- ancillary_mdlm_encrypted_64.json: the full encrypted masked-diffusion generation (stretch goal), run on CRC.
The report and slides are rebuilt by build_report.py and build_slides.js.
'''
files['SHA256SUMS'] = ''.join(hashlib.sha256(b).hexdigest() + '  ' + n + '\n' for n, b in sorted(files.items())).encode()
with ZipFile(out / 'Reproduction.zip', 'w', ZIP_DEFLATED, compresslevel=7) as z:
    for n, b in files.items():
        z.writestr(n, b)
with ZipFile(out / 'Reproduction.zip') as z:
    assert z.testzip() is None
print(len(files), (out / 'Reproduction.zip').stat().st_size)
