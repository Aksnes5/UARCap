"""Pair by video. Preserve the original two-tailed bootstrap and separate sensitivity families."""
from incremental import *
d=P(sys.argv[1])
live,ids,preds,refs,scores,receipts,_=load(d)
sys.path.insert(0,str((d.parent/'ready/research/uarcap_query_guided_selection/src').resolve()))
from uarcap_qfes.stats_analysis import source_clustered_bootstrap_paired
snap=read(out/'LATEST_SERVER_SNAPSHOT.json')
assert sha((live/'public_artifacts/index.json').read_bytes())==snap['source_sha256']['public_artifacts/index.json']
def holm(data,n,field,key):
 assert len(data)<=n
 high=0.
 for i,z in enumerate(sorted(data,key=lambda x:x[field])):
  high=max(high,min(1,z[field]*(n-i)));z[key]=round(high,7)
def calc(q,x,B):
 rr.DRAWS=B
 stat=rr.boot(x)
 if B==2000:
  core=source_clustered_bootstrap_paired(dict(zip(q,x)),dict.fromkeys(q,0.),n_boot=B,seed=42,scale_factor=1.)
  assert abs(core['mean_diff']-stat['delta'])<.000052 and abs(core['p_two_sided']-stat['p_raw'])<1e-8
  assert max(abs(core['ci95_'+k]-stat[m]) for k,m in [('low','lo'),('high','hi')])<.00006
 return stat
flat=[];diagnostics=[];texts=[];examples=[];score_effects=[]
stop=set('a an the of is in to on with at it and for are by as that this was has from his her he she they their some be being man woman person people someone something video showing shown shows doing there two one'.split())
def words(t):return set(re.findall('[a-z]+',t.lower()))-stop
for sn,q in ids.items():
 x=scores[sn]
 def arm(db,k,m):
  if m=='F2':return (arm(db,k,'F2A')+arm(db,k,'F2B'))/2
  return x[tid(db,k,m)]
 def f(k,m):return arm(F,k,m)
 comp={'1':f(7,'Original')-arm(M,7,'Original'),'2':f(7,'Original')-f(5,'Original')-arm(M,7,'Original')+arm(M,5,'Original')}
 broad={}
 for db in [F,M]:
  for method in ['d','cf']:
   v=x[task(db,7)]-x[task(db,1)]-x[task(db,7,method)]+x[task(db,1,method)]
   if db==F:comp['3_'+method]=v
   else:broad['3_msr_'+method]=v
  for k in [5,7]:
   if tid(db,k,'F5') not in x:continue
   for code,ref in [('4','Original'),('5','F2'),('6','F1'),('7_F3','F3'),('7_F4','F4')]:
    try:comp[f'{code}_{db}_k{k}']=arm(db,k,'F5')-arm(db,k,ref)
    except KeyError:continue
 exp={}
 for m in ['F1','F2A','F2B','F2','F3','F4','F5']:
  for k in (5,7):
   if m!='F5':exp[f'{m}-Original@{k}']=f(k,m)-f(k,'Original')
  exp[f'DID_{m}-Original']=(f(7,m)-f(7,'Original'))-(f(5,m)-f(5,'Original'))
 for r in ['F1','F2','F3','F4']:
  exp['DID_F5-'+r]=(f(7,'F5')-f(7,r))-(f(5,'F5')-f(5,r))
 for k in (5,7):exp[f'F4-F3@{k}']=f(k,'F4')-f(k,'F3')
 for B in (2000,10000):
  def stats(group,t):
   return [dict(split=sn,draws=B,scope=t,contrast=k,**calc(q,u,B)) for k,u in group.items()]
  rows=stats(comp,'available_protocol');more=stats(broad,'only_in_29');xp=stats(exp,'post_hoc')
  for key in ['p_raw','p_plus']:
   holm(rows,25,key,key+'_holm25')
   holm(rows+more,29,key,key+'_holm29')
   holm(xp,len(xp),key,key+'_holm_exp')
  flat+=rows+more+xp
 # Fixed-IDF decomposition restricted to the exact same formal captions.
 loc=[ids['test2990'].index(i) for i in q]
 for k in (5,7):
  p5,p4=[tid(F,k,v) for v in ('F5','F4')]
  u=x[p5]-x[p4];z=(scores['test2990'][p5]-scores['test2990'][p4])[loc]
  changed=np.array([preds[p5][i]!=preds[p4][i] for i in q])
  assert np.all(abs(u[~changed])<1e-8)
  rank=np.argsort(-np.abs(u))
  def trim(n):return float(u[rank[n:]].mean())
  score_effects.append(dict(split=sn,k=k,n=len(q),changed=int(sum(changed)),same=int(sum(~changed)),win=int(sum(u>1e-10)),loss=int(sum(u< -1e-10)),score_tie=int(sum(abs(u)<=1e-10)),own_IDF=float(u.mean()),full_IDF=float(z.mean()),mean_on_changed=float(u[changed].mean()),gain_mass=float(u[u>0].sum()/len(q)),loss_mass=float(u[u<0].sum()/len(q)),without_1_largest_abs=trim(1),without_5_largest_abs=trim(5),without_10_largest_abs=trim(10),q10_50_90_on_changed=np.percentile(u[changed],[10,50,90]).tolist()))
  if sn=='test2690':
   for idx in list(rank[:5])+list(np.argsort(-u)[:3]):
    i=q[idx];examples.append(dict(k=k,id=P(i).stem,delta=float(u[idx]),F4=preds[p4][i],F5=preds[p5][i]))
 if sn!='test2690': continue
 g={i:words(' '.join(refs[i])) for i in q};df=Counter(w for v in g.values() for w in v)
 pairs=[(tid(F,k,'F4'),tid(F,k,'F5'),f'F4_to_F5_k{k}') for k in (5,7)]
 pairs+=[(tid(F,5,m),tid(F,7,m),m+'_5to7') for m in methods]
 pairs+=[(task(F,5,m),task(F,7,m),m+'_5to7') for m in ('d','cf')]
 cases={'video9422','video7011','video7361','video9141'}
 for first,last,name in pairs:
  c=Counter()
  for idx,i in enumerate(q):
   v,w=preds[first][i],preds[last][i];A,B=words(v),words(w)
   new,gone=B-A,A-B;up,down=new&g[i],gone&g[i]
   rare=lambda s:{t for t in s if df[t]<=.01*len(q)}
   c.update(dict(changed=int(v!=w),new_supported=len(up),lost_supported=len(down),new_outside=len(new-g[i]),lost_outside=len(gone-g[i]),gain_rare=len(rare(up)),lose_rare=len(rare(down)),gain_supported_videos=int(bool(up)),lose_supported_videos=int(bool(down)),lose_rare_videos=int(bool(rare(down))),gain_rare_videos=int(bool(rare(up))),generic_proxy=int(len(B&g[i])<len(A&g[i]) and len(B)<=len(A)),specific_proxy=int(len(B&g[i])>len(A&g[i])),outside_added_videos=int(bool(new-g[i]))))
   if P(i).stem in cases and name.endswith('5to7'):
    texts.append(dict(video=P(i).stem,method=name[:-5],k5=v,k7=w,delta=float(x[last][idx]-x[first][idx])))
  diagnostics.append(dict(comparison=name,n=len(q),**c))
csvout('QFES_OUTPUT_PROXY.csv',diagnostics)
csvout('QFES_CASE_TRAJECTORIES.csv',texts)
csvout('QFES_INCREMENTAL_PAIRS.csv',[{h:z.get(h,'') for h in list(dict.fromkeys(k for o in flat for k in o))} for z in flat])
save('F4_F5_OUTPUT_DIAGNOSTICS.json',dict(by_split=score_effects,selected_extremes=list({(z['id'],z['k']):z for z in examples}.values())))
save('QFES_INCREMENTAL_STATISTICAL_REPORT.json',dict(snapshot=snap['sha'],score='CIDEr x100, split-specific fixed IDF per sample',seed=42,draws=[2000,10000],ordered_unit='same validated video ID across arms and k, sorted, no source clusters supplied',replay='numpy default_rng; every 2000 result checked against source_clustered_bootstrap_paired at 028e8bc',p_raw='2*min(count<=0,count>=0)/B capped at 1; 0 means zero observed tail',p_plus='2*(smaller tail+1)/(B+1) capped; sensitivity only',F2='paired per-video average before resampling',family='separate split and draw count, missing contrasts reserved as p=1, 25/29 are sensitivities, CONF8 pending, no final decisions',available25=len(comp),available29=len(comp)+len(broad),post_hoc_family=len(exp),interval='marginal percentile 95%',DID='(arm7-control7)-(arm5-control5), exploratory',rows=flat))
print(len(flat),len(comp),len(exp))
