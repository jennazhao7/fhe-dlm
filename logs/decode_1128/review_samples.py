import argparse,json,math
from pathlib import Path
from statistics import mean
from control import D
vocab={i:t for t,i in json.loads((D/'vocab.json').read_text()).items()}
kept=list(range(33,127))+list(range(161,173))+list(range(174,256))
mapping={chr(i):i for i in kept}
for n,b in enumerate(i for i in range(256) if i not in kept):
    mapping[chr(256+n)]=b

def decode(ids):
    chunks=[]
    for t in ids:
        if t==50256:chunks.extend(b'<|endoftext|>')
        else: chunks.extend(mapping[c] for c in vocab[t])
    return bytes(chunks).decode('utf8',errors='replace')
def show(path,allsets=False):
    for k,s in json.loads(path.read_text())['settings'].items():
        cfg=s['config'];rows=s['rows']
        ppl=math.exp(mean(r['nll'] for r in rows));eos=mean(r['eos'] for r in rows)
        if not allsets and ppl>=27.07725609 and eos<=.5:continue
        print(path.stem, cfg['steps'],cfg['top_p'],cfg['temp'],round(ppl,2),round(eos,2))
        for i in (0,len(rows)//5,2*len(rows)//5,3*len(rows)//5,4*len(rows)//5):
            print(i, ' '.join(decode(rows[i]['tokens']).split())[:240])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('glob');p.add_argument('--all',action='store_true')
    a=p.parse_args()
    for path in sorted((D/'raw').glob(a.glob)):show(path,a.all)
