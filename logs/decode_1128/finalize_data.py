"""Copy only audited grid data. Keep validation separate from the primary raw directory."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from control import D, ROOT
data=ROOT/'results/plain/decode_grid_1832810_1832806'
raw=data/'raw'
raw.mkdir(exist_ok=True)
terminal=json.loads((D/'terminal.json').read_text())
files=sorted({r['source'] for r in terminal['settings']})
assert all(not f.startswith('g0') for f in files)
for fn in files:
    shutil.copyfile(D/'raw'/fn,raw/fn)
assert sorted(p.name for p in raw.glob('*.json'))==files
python=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3'
subprocess.run([python,ROOT/'scripts/summarize_decode_grid.py',raw,data/'summary.json'],check=True)
assert json.loads((data/'summary.json').read_text())==terminal
check=subprocess.check_output([python,D/'ar_checks.py',raw],env={**__import__('os').environ,'PYTHONPATH':str(ROOT/'scripts')},text=True)
(data/'ar_checks.json').write_text(check)
print('Consistent AR checks:',[(c['draft'],c['p']) for c in json.loads(check) if c['ci95'][0]<=1<=c['ci95'][1]])
for file in [*sorted(raw.glob('*.json')),data/'summary.json',data/'validation.json',data/'ar_checks.json']:
    assert json.loads(file.read_text())
print(len(files),'raw files;',len(terminal['settings']),'settings;',sum(r['config']['n'] for r in terminal['settings']),'sequences.')
