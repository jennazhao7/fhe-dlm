import os,sys,json,math
from pathlib import Path
os.environ["FHEDLM_GPU"]="1";os.environ["FHEDLM_PACKED"]="1"
import e0_cost_model as m
r=json.loads(Path(sys.argv[1]).read_text())
C=m.load_costs("results/e0_microbench.json");m.MV['per_diag']=C['matvec_per_diag']
rows=[]
for count in sorted({int(v['passes']) for v in r['matched'] if v['sampler']=='fixedk'}):
    pc=m.pass_cost(256,256,C,max(1,round(256/count)))
    rows.append((f'DLM, {count} calls',count,pc['server_s']*count/256/60))
for a in sorted(r['ar_sensitivity'],key=lambda x:x['draft']):
    if a['top_p']!=r['primary']['top_p']:continue
    calls=a['N_AR'];draft=a['draft']; rounded=round(calls)
    secs=sum(m.pass_cost(draft+1,min(256,int(i*256/rounded)+draft+1),C,max(1,round(256/calls)))['server_s']
             for i in range(rounded))*calls/rounded
    rows.append((f'Speculative AR, draft {draft}',calls,secs/256/60))
lines=['# Projected server cost per committed token','','Projected from the cost model, not measured. The calculation uses the observed model-call counts for 256 tokens. It applies the E0 operation counts, one-GPU matvec timings and four-GPU bootstrap timings. The E0 packed path covers single-ciphertext AR queries. A 256-token DLM query uses its multi-ciphertext path. Each DLM call covers the whole 256-token context. Each AR verify call covers the draft and the bonus position, with a growing context. The estimate omits draft computation, client work, network transfer, process restart and key setup. The AR context grows linearly with the observed mean number of verifier calls. E0 assumes fixed normalization, degree-31 GELU and squared attention. The measured quality belongs to the actual plaintext models and cannot establish the quality of this surrogate AR circuit.','','| Setting | Mean calls | Projected server min/token |','|---|---:|---:|']
lines += [f'| {n} | {c:.1f} | {v:.2f} |' for n,c,v in rows]
lines += ['', 'For a DLM budget of P calls, server min/token = P × pass_cost(256, 256).server_s / (60 × 256). For a draft of d and N mean verifier calls, set J = round(N). Sum pass_cost(d + 1, min(256, floor(256 i/J) + d + 1)).server_s for i from 0 to J − 1. Multiply the sum by N/J and divide by 60 × 256. Both formulas use scripts/e0_cost_model.py with FHEDLM_GPU=1 and FHEDLM_PACKED=1.']
Path(sys.argv[2]).write_text('\n'.join(lines)+'\n')
