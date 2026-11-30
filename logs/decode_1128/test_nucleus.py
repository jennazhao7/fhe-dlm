import torch
from transformers import GPT2Config,GPT2LMHeadModel
import decode_grid as d
torch.set_num_threads(2); torch.manual_seed(28)
d.pp.BOS=0; d.pp.DEV='cpu'
def make():
    cfg=GPT2Config(vocab_size=5,n_positions=40,n_embd=16,n_layer=1,n_head=2,
                   attn_pdrop=0,resid_pdrop=0,embd_pdrop=0,bos_token_id=0,eos_token_id=0)
    m=GPT2LMHeadModel(cfg).eval()
    m.lm_head=torch.nn.Linear(16,5)
    return m
t,q=make(),make()
with torch.no_grad():
    q.lm_head.bias.add_(torch.tensor([-1.2,-.9,.5,.9,1.3]))
for p in (1.,.95,.9):
    stats=[]
    xs,c=d.spec_ar(t,t,32,12,torch.Generator().manual_seed(5432),p,3,stats)
    assert set(stats)=={3} and set(c)=={3}
    print(p,len(stats),'full blocks accepted with identical draft')
    prefix=torch.zeros(1,1,dtype=torch.long); mass=torch.ones(1)
    with torch.no_grad():
        for step in range(3):
            prob=d.truncated(t(prefix,use_cache=False).logits[:,-1],p)
            mass=(mass[:,None]*prob).flatten()
            prefix=torch.cat([prefix.repeat_interleave(5,0),torch.arange(5).repeat(len(prefix))[:,None]],1)
        expected=(mass[:,None,None]*torch.nn.functional.one_hot(prefix[:,1:],5)).sum(0)
    draws=[d.spec_ar(t,q,128,3,torch.Generator().manual_seed(5700+i),p,2)[0] for i in range(24)]
    error=(torch.nn.functional.one_hot(torch.cat(draws),5).float().mean(0)-expected).abs().max().item()
    print(p,'max token frequency error',error)
    assert error<.04
