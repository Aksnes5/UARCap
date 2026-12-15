"""Repeated candidate across slots. Observed support only, without assigning causes."""
from u0_recheck import *
A=[x for x in map(json.loads,gzip.open(u/'U0_RECOVERED_ACTIONS.jsonl.gz')) if x['scales']['U1']]
groups=collections.defaultdict(lambda:collections.defaultdict(list))
for x in A:
 if x['candidate_text']:groups[x['video_id']][(x['candidate_video_id'],x['candidate_text'])].append(x)
pairs=[];rect=[]
for v,g in groups.items():
 for (k,s),li in g.items():
  for x,y in itertools.combinations(li,2):
   assert x['slot_index']!=y['slot_index']
   p,q=[a['utility_y_cider_x100'] for a in [x,y]]
   pairs.append((v,x['source_anon_key'],'M' if k.startswith('video') else 'F',x['new_prompt_tokens']==y['new_prompt_tokens'],x['caption'].strip()!=y['caption'].strip(),p*q<0,abs(p-q),max(p,q)>0>=min(p,q)))
 for e,f in itertools.combinations(g.values(),2):
  s,t=[{a['slot_index']:a['utility_y_cider_x100'] for a in li} for li in (e,f)]
  for i,h in itertools.combinations(sorted(s.keys()&t.keys()),2):
   rect.append([v,(s[i]-t[i])-(s[h]-t[h])])
res={}
for n,ls in [('all',pairs),('external',[q for q in pairs if q[2]=='F']),('equal_token',[q for q in pairs if q[3]])]:
 res[n]=dict(n=len(ls),videos=len({q[0] for q in ls}),sources=len({q[1] for q in ls}),outputs_differ=sum(q[4] for q in ls),opposite=sum(q[5] for q in ls),only_one_positive=sum(q[7] for q in ls),abs_difference=np.mean([q[6] for q in ls]))
res['rectangles']=dict(n=len(rect),videos=len({q[0] for q in rect}),nonzero=sum(abs(z0)>1e-6 for v,z0 in rect))
save('SLOT_CHECKS.json',res)
print(res)
