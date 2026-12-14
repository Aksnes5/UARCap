"""Descriptive edit strata, not an inference rule or a learned verifier."""
from replay import *
import zipfile
l,ids,pr,refs,scores,rec,checks=load(d/'live14')
with zipfile.ZipFile(d/'public14.zip') as z:
 url={x['video_id']:x['url'] for x in json.loads(z.read('test_videodatainfo.json'))['videos']}
rows=[]
for sn in ['test2690','dev300']:
 q=ids[sn];S=scores[sn]
 c=np.unique([url[P(x).stem] for x in q],return_inverse=True)[1].ravel()
 n=len(set(c));rng=np.random.default_rng(42)
 W=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(10000)],dtype=np.float32)
 den=W@np.bincount(c)
 for alt in ['p0__videoufo_full__original__k5','p1__msrvtt_orig__cf__k5','p1__msrvtt_orig__d__k7']:
  base='p0__msrvtt_orig__original__k5'
  diff=S[alt]-S[base]
  def distance(i):
   a,b=[re.findall('[a-z0-9]+',pr[t][i].lower()) for t in (base,alt)]
   while a and b and a[0]==b[0]:a.pop(0);b.pop(0)
   while a and b and a[-1]==b[-1]:a.pop();b.pop()
   return max(len(a),len(b)),min(len(a),len(b))
  span,small=np.array([distance(i) for i in q]).T
  for name,mask in [('one_substitution',(span==1)&(small==1)),('one_edit',span==1),('up_to_two',(span>0)&(span<=2)),('up_to_three',(span>0)&(span<=3)),('longer',span>3),('all',span>=0)]:
   plus=np.maximum(0,diff)*mask;minus=np.maximum(0,-diff)*mask
   b=W@np.bincount(c,weights=plus)/den
   rows.append(dict(split=sn,alternative=alt,span=name,n=int(mask.sum()),wins=int(((diff>1e-8)&mask).sum()),gross_gain=plus.mean(),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5),gross_loss=minus.mean(),sd_all=diff.std(ddof=1)))
table('EDIT_CEILINGS.csv',rows)
