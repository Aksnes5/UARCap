"""Equal action counts and source exposure. Does not train a policy."""
from u0_recheck import *
a,t=[[x for x in map(json.loads,gzip.open(next(u.glob('*'+k+'*.gz')))) if x['scales']['U1']] for k in ['RECOVERED','VIDEO_POOL']]
t={x['video_id']:x for x in t}
z=j(next((d/'res1').rglob('SOURCE_SPLIT_MANIFEST.json')))
mp={i:k for k,v in z['splits_videos'].items() for i in v}
refs=collections.defaultdict(list)
for x in j(d/'trainval15.json')['sentences']:refs[x['video_id']].append(x['caption'])
B=collections.defaultdict(lambda:{'M':[],'F':[]})
src={};usage=collections.defaultdict(list)
for x in a:
 i=x['video_id'];src[i]=x['source_anon_key']
 if x['action_label']=='keep_original':continue
 vid=x['candidate_video_id'];k='M' if vid.startswith('video') else 'F'
 assert any(c['video_id']==vid and c['caption']==x['candidate_text'] for c in t[i]['raw_'+('indb' if k=='M' else 'crossdb')+'_candidates'])
 val=x['utility_y_cider_x100']
 B[i][k].append((val,vid,x['candidate_text'],x['slot_index'],x['delta_tokens']))
 if k=='M':usage[mp[vid]].append((i,vid,x['candidate_text'] in refs[vid]))
print('splits',[(k,len(v)) for k,v in usage.items()])
def audit(seq):
 return dict(records=len(seq),exact=sum(q for i,j,q in seq),videos=len({i for i,j,q in seq}),donors=len({j for i,j,q in seq}),exact_donors=len({j for i,j,q in seq if q}),exact_queries=len({i for i,j,q in seq if q}))
out={k:audit(v) for k,v in usage.items()}
out['dev_rep']=audit(usage['dev_300']+usage['replication_300'])
save('DONOR_CHECK.json',out)
blocks=collections.defaultdict(list)
for i in t:
 m,f=B[i]['M'],B[i]['F']
 for kind in ('all_observed','different_candidate','exclude_heldout_donors','equal_token','same_slot_token'):
  mm=list(m);ff=list(f)
  if kind=='exclude_heldout_donors':mm=[p for p in mm if mp[p[1]] in ('reserve_train_pool','train_512')]
  def ok(p,q,w):
   if kind=='different_candidate':return p[1:3]!=q[1:3]
   if kind=='equal_token':return p[-1]==q[-1]==w[-1]
   if kind=='same_slot_token':return p[-2:]==q[-2:]==w[-2:]
   return True
  vals=[]
  for p,q,w in itertools.product(mm,mm,ff):
   if p==q or not ok(p,q,w):continue
   u1,u2,uf=[v0[0] for v0 in (p,q,w)]
   h=max(u1,0);h2=max(u2,h);hf=max(uf,h)
   vals.append([h,h2,hf,h2-h,hf-h,hf-h2,uf-u2,int(uf>max(u1,u2,0))])
  if vals:blocks[kind].append((src[i],np.mean(vals,axis=0)))
rows=[]
for kind,vs in blocks.items():
 ids,nums=zip(*vs)
 rows+=boot(nums,ids,[kind+'_'+name for name in ['M','MM','MF','second_M','second_F','MF_minus_MM','forced_F_minus_M','F_exceeds_both']])
table('MATCHED_BUDGET.csv',rows)
print(out)
for x in rows:
 if 'minus_MM' in x['metric'] or x['metric'].startswith('all'):print(x['metric'],x['n'],x['sources'],*[round(x[k],4) for k in ['mean','lo','hi']])
