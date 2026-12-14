"""Retrospective feasibility bounds on selected cases only. No ranking or generation."""
from replay import *
data=json.loads((d/'live14/research/uarcap_v3_live_status/retrieval_case_analysis/ALL_CASES.json').read_bytes())['cases']
def words(s):
 return set(re.findall('[a-z]+',s.lower()))-set('a an in the for is are was there this on into of at by to and with it he she that as his her from some'.split())
def union(s):return set().union(*[words(x) for x in s])
rows=[]
for k in (5,7):
 for x in data:
  gold=union(x['official_gt_captions'])
  for lib in ('msrvtt','videoufo'):
   base=[t['caption'] for t in x['retrieval']['msrvtt']['reranked_top20'][:k]]
   pool=[t['caption'] for t in x['retrieval'][lib]['reranked_top20']][k if lib=='msrvtt' else 0:]
   for strict in [True,False]:
    pairs=[]
    for i,m in enumerate(base):
     for f in pool:
      if (len(f.split())==len(m.split()) if strict else len(f.split())<=len(m.split())):
       new=union(base[:i]+[f]+base[i+1:])
       pairs.append((len((new-union(base))&gold),len((union(base)-new)&gold),len((new-union(base))-gold)))
    rows.append(dict(id=x['case_id'],k=k,source=lib,budget='exact' if strict else 'at_most',slots=len(pairs),novel=int(any(a for a,b,c in pairs)),net=int(any(a>b for a,b,c in pairs)),no_loss=int(any(a and not b for a,b,c in pairs)),no_extra=int(any(a and not b and not c for a,b,c in pairs))))
table('SLOT_COVERAGE.csv',rows)
for k in (5,7):
 for lib in ('msrvtt','videoufo'):
  for m in ('exact','at_most'):
   a=[x for x in rows if x['k']==k and x['source']==lib and x['budget']==m]
   print(k,lib,m,sum(x['slots']>0 for x in a),[sum(x[f] for x in a) for f in ['novel','net','no_loss','no_extra']])
