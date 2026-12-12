"""Describe dev-to-test reversals with common test2990 IDF and independent resampling of two groups."""
from incremental import *
live,ids,preds,refs,scores,receipts,_=load(P(sys.argv[1]))
rows=[]
for k in [5,7]:
 a,b=tid(F,k,'F5'),tid(F,k,'F4')
 for mode in ['within_split','common_2990']:
  diff={}
  for s in ['dev300','test2690']:
   q=ids[s];ix={v:i for i,v in enumerate(ids['test2990'])}
   if mode=='within_split':diff[s]=scores[s][a]-scores[s][b]
   else:diff[s]=(scores['test2990'][a]-scores['test2990'][b])[[ix[i] for i in q]]
  u,v=diff.values()
  rng=np.random.default_rng(42)
  def sample(x):return np.concatenate([x[rng.integers(len(x),size=(100,len(x)))].mean(axis=1) for _ in range(100)])
  draw=sample(u)-sample(v)
  rows.append(dict(k=k,IDF=mode,dev=u.mean(),test=v.mean(),dev_minus_test=u.mean()-v.mean(),lo=np.percentile(draw,2.5),hi=np.percentile(draw,97.5)))
csvout('QFES_SPLIT_DRIFT.csv',rows)
print(rows)
