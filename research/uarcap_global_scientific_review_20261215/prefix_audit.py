"""Existing MSR predictions only. Surface tokens, never decode-model logits."""
from audit_cpu import *
import numpy as np
a=l/'public_artifacts';idx=j(a/'index.json')['entries']
def get(t):
 b=idx[t];load=lambda x:json.loads(lzma.decompress((a/b[x+'_xz']).read_bytes()))
 y=load('metrics')['splits']['test2690']['per_sample_cider']
 h={x['image_name']:x['prediction'] for x in load('prediction')}
 assert set(y)<=set(h) and len(y)==2690
 return h,y
m,ms=get('p0__msrvtt_orig__original__k5')
rows=[]
for tag,task in [('F5','p0__videoufo_full__original__k5'),('CF5','p1__msrvtt_orig__cf__k5'),('D7','p1__msrvtt_orig__d__k7'),('M7','p0__msrvtt_orig__original__k7'),('A3','p5__msrvtt_orig__a3_joint_qfes_adaptive')]:
 f,fs=get(task);b=collections.defaultdict(list)
 for i in ms:
  x=m[i].lower().strip().split();y=f[i].lower().strip().split()
  k=next((j0 for j0,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
  g='equal' if x==y else 'end' if k==min(len(x),len(y)) else 'first' if k==0 else '2-3' if k<3 else '4+'
  b[g].append((fs[i]-ms[i])*100)
 for k,x in b.items():
  y=np.array(x);rows.append(dict(alternative=tag,first_word_difference=k,n=len(x),wins=int((y>1e-8).sum()),losses=int((y< -1e-8).sum()),positive_ceiling=float(np.maximum(y,0).sum()/2690),negative_exposure=float(np.minimum(y,0).sum()/2690)))
table('PREFIX_OPPORTUNITY.csv',rows)
print([(q['alternative'],q['first_word_difference'],q['n'],round(q['positive_ceiling'],3)) for q in rows])
