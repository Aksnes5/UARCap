"""Paired legacy score audit. Fixed split IDF. Omits MSVD."""
from audit_cpu import *
import numpy as np
with zipfile.ZipFile(d/'public14.zip') as z:
 raw=z.read('test_videodatainfo.json')
 assert sha(raw)=='1d09999f3d32311063889e8a5f351988a116d58b9dc3c1ed5a5ce90a4ff8d95d'
 sources={x['video_id']:x['url'] for x in json.loads(raw)['videos']}
a=l/'public_artifacts';idx=j(a/'index.json')['entries']
def get(t):
 b=idx[t]
 return json.loads(lzma.decompress((a/b['metrics_xz']).read_bytes()))['splits']['test2690']['per_sample_cider']
pairs=[('p5__'+db+'__a3_joint_qfes_adaptive','p5__'+db+'__fixed_mean_token_matched_ctrl') for db in ['msrvtt_orig','videoufo_100k','videoufo_full']]
pairs+=[('p4a__chain_c_videoufo_500k__original__k7','p4a__chain_c_videoufo_500k__original__k5'),('p10__videoufo_500k__d__k7','p0__videoufo_500k__original__k7')]
for k in ['10k','100k','250k','500k','full']:
 for n in ['5','7']:
  pre=('p2' if k=='full' else 'p3')+'__videoufo_'+k+'__'
  pairs.append((pre+'f5_qfes_joint__k'+n,pre+'f2a_random_span_seedA__k'+n))
q=sorted(get(pairs[0][0]));g,c=np.unique([sources[P(x).stem] for x in q],return_inverse=True)
n=len(g);c=c.ravel();assert (len(q),n)==(2690,2004)
diff=[]
for a1,b1 in pairs:
 x,y=get(a1),get(b1);assert sorted(x)==sorted(y)==q
 diff.append(np.array([(x[k]-y[k])*100 for k in q]))
diff.append(np.mean(diff[-10:],axis=0));pairs.append(('mean10','paired'))
d0=np.stack([np.bincount(c,weights=arr) for arr in diff],axis=1);count=np.bincount(c)
rng=np.random.default_rng(42);out=[]
for _ in range(100):
 z=rng.integers(n,size=(100,n))
 out.append(d0[z].sum(axis=1)/count[z].sum(axis=1)[:,None])
y=np.vstack(out);rows=[]
for i,(k,ref) in enumerate(pairs):
 lo,hi=np.percentile(y[:,i],[2.5,97.5])
 rows.append(dict(candidate=k,base=ref,delta=diff[i].mean(),lo=lo,hi=hi,p=min(1.,2*(1+min(sum(y[:,i]<=0),sum(y[:,i]>=0)))/10001)))
table('V3_PAIRED_RECHECK.csv',rows)
print(rows[:5],rows[-1])
