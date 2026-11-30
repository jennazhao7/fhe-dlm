from control import remote,D
import json
raw=remote('cat hf-cache/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/vocab.json','vocab')
start=raw.index(b'{')
vocab=json.loads(raw[start:])
assert len(vocab)==50257
(D/'vocab.json').write_bytes(raw[start:])
