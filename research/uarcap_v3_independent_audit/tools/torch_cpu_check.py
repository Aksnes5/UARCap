"""CPU-only PyTorch tests. Synthetic tokenizer IDs, no model or video loading."""
from pathlib import Path as P
import os
import sys
import random
import json
import numpy as np
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(P(sys.argv[1]).resolve()/'research/uarcap_query_guided_selection/src'))
import torch
from uarcap_qfes import sp02_shard_determinism as rng,eval_adapter as ev

assert torch.version.cuda is None
def tokenize(texts,context_length=77,cut=False):
    rows=torch.zeros((len(texts),context_length),dtype=torch.long)
    for i,s in enumerate(texts):
        ids=[510]+[int(b)+1 for b in s.encode()]+[511]
        if not cut and len(ids)>context_length:
            raise RuntimeError("too long")
        ids=ids[:context_length]
        rows[i,:len(ids)]=torch.tensor(ids)
    return rows

wrap=ev.make_clip_tokenize_compat(tokenize)
sizes=[2,3,5,7,16,77]
n=0
for size in sizes:
    words=['','空格  ','🚲'*30]+['A'*m for m in range(0,100)]
    y=wrap(words,size,True)
    assert y.dtype==torch.long and tuple(y.shape)==(len(words),size)
    for text,row in zip(words,y):
        v=([510]+[b+1 for b in text.encode()])[:size-1]+[511]
        assert row.tolist()==v+[0]*(size-len(v))
        assert torch.equal(row,wrap(text,size,True)[0])
        assert int(row.argmax())==len(v)-1
        n+=1

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)
g=torch.Generator().manual_seed(42)
def sample():
    return (random.random(),np.random.rand(),torch.rand(4).tolist(),torch.rand(4,generator=g).tolist())
snap=rng.capture_rng_state()
a=sample()
r=rng.restore_rng_state(snap)
b=sample()
assert a[:3]==b[:3] and a[3]!=b[3]
result=dict(torch=torch.__version__,device="CPU",synthetic_rows=n,sizes=sizes,
            restored=r,default_streams_exact=a[:3]==b[:3],extra_generator_exact=a[3]==b[3],
            real_xclip=False)
print(result)
(P(__file__).resolve().parents[1]/'TORCH_CPU_CHECK.json').write_text(json.dumps(result,indent=2)+'\n',newline='\n')
