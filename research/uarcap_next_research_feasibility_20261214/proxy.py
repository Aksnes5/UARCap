from replay import *
import subprocess,zipfile
from collections import Counter
l=d/'live14/research/uarcap_v3_live_status'
j=lambda p:json.loads(p.read_bytes())
with zipfile.ZipFile(d/'public14.zip') as z:
 b=z.read('test_videodatainfo.json');urls={x['video_id']:x['url'] for x in json.loads(b)['videos']}
h=hashlib.sha256(b).hexdigest()
raw=subprocess.check_output(['git','--no-lazy-fetch','show','bb1ab76:external/external_test_top20.json'])
a=json.loads(raw)
e=j(l/'retrieval_case_analysis/EVIDENCE_MANIFEST.json')['source_inputs']
z=j(l/'retrieval_case_analysis/ALL_CASES.json')['cases']
T=[[u['caption'] for u in v['retrieval']['videoufo']['raw_top20']] for v in z]
A=[[u['caption'] for u in a[v['query_video_image_key']]] for v in z]
out0=dict(data_sha=h,bind=h==e['ground_truth']['sha256'],pool_sha=hashlib.sha256(raw).hexdigest(),cases=[dict(k=k,same_order=sum(t[:k]==v[:k] for t,v in zip(T,A)),same_set=sum(set(t[:k])==set(v[:k]) for t,v in zip(T,A))) for k in (1,5,20)])
print(out0)
def f(items):
 s=[x['score'] for x in items];sets=[set(x['caption'].lower().split()) for x in items];c=[x.split('.')[0] for it in items for x in it['clip_ids']]
 return [s[0],np.mean(s),np.std(s),s[0]-s[1],s[0]-s[-1],np.mean([len(t) for t in sets]),len(set.union(*sets)),len(set(c))/len(c),np.mean([len(t&u)/len(t|u) for i,t in enumerate(sets) for u in sets[:i]])]
keys=['top','mean','sd','gap12','gap20','words','vocab','sources','jaccard']
def vectors(sn):
 def val(b):
  key='p0__'+b+'__original__k5'
  p=j(l/'public_artifacts/index.json')['entries'][key]
  return json.loads(__import__('lzma').decompress((l/'public_artifacts'/p['metrics_xz']).read_bytes()))['splits'][sn]['per_sample_cider']
 m,v=val('msrvtt_orig'),val('videoufo_full')
 ids=sorted(m);x=np.array([f(a[i]) for i in ids])
 return x,100*np.array([v[i]-m[i] for i in ids]),[urls[P(i).stem] for i in ids]
X,y,u=vectors('dev300');Z,t,h=vectors('test2690');keep=np.array([i not in set(u) for i in h])
g,c=np.unique(h,return_inverse=True);c=c.ravel();rng=np.random.default_rng(42)
W=np.array([np.bincount(rng.integers(len(g),size=len(g)),minlength=len(g)) for _ in range(10000)],dtype=np.float32)
den=W@np.bincount(c)
rows=[]
def compare(name,mask):
 d0=mask*t;boot=W@np.bincount(c,weights=d0)/den
 rows.append(dict(rule=name,select_rate=mask.mean(),gain=d0.mean(),lo=np.percentile(boot,2.5),hi=np.percentile(boot,97.5),disjoint_gain=d0[keep].mean()))
compare('above_dev_median_top1',Z[:,0]>np.median(X[:,0]))
for i,label in enumerate(keys+['joint']):
 cols=[i] if i<len(keys) else list(range(len(keys)))
 make=lambda x:np.column_stack([np.ones(len(x)),x[:,cols]])
 compare(label,(make(Z)@np.linalg.lstsq(make(X),y,rcond=None)[0])>0)
save('ARCHIVE_PROXY.json',dict(**out0,scope='historical VideoUFO archive only, k5, not bound to production Top20',rows=rows))
print([(x['rule'],round(x['gain'],4),round(x['disjoint_gain'],4)) for x in rows])
