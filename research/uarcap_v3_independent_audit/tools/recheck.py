"""Python 3.11 + numpy. Pass a live status directory and the frozen repository root.
Outputs only aggregates to the audit directory. Do not run Python with -O."""
import json,sys,csv,lzma,hashlib,re
from pathlib import Path as P
from collections import Counter
import numpy as np
out=P(__file__).resolve().parents[1]
def save(n,d):(out/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
def csvout(n,rs):
 with (out/n).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(path):return json.loads(path.read_bytes())
def inputs(l,root):
 a=l/'public_artifacts';idx=read(a/'index.json')['entries'];m=root/'manifests'
 ids={n:(m/f'msrvtt_{k}.tsv').read_text().splitlines() for n,k in [('test2990','test2990'),('test2690','untouched2690')]}
 ids['dev300']=['datasets/MSRVTT-v2/videos/'+i+'.mp4' for i in (root/'dev300_queries.txt').read_text().splitlines()]
 assert all(x==sorted(set(x)) and len(x)==int(re.search(r'\d+',n)[0]) for n,x in ids.items())
 assert set(ids['test2990'])==set(ids['test2690'])|set(ids['dev300'])
 tab={r['task_id']:r for r in csv.DictReader((l/'ALL_EXPERIMENT_RESULTS.csv').open(encoding='utf8'))}
 assert tab.keys()==idx.keys()
 for line in (a/'SHA256SUMS.txt').read_text().splitlines():
  h,f=line.split(None,1);assert sha((a/f).read_bytes())==h,f
 scores={sn:{} for sn in ids};pred={};refs={};runs=[];receipts={}
 for tid,e in sorted(idx.items()):
  files={}
  for k in ['prediction_xz','metrics_xz','receipt']:
   b=(a/e[k]).read_bytes();assert sha(b)==e[k+'_sha256'],(k,tid)
   files[k]=lzma.decompress(b) if k.endswith('xz') else b
  h=sha(files['prediction_xz']);r=receipts[tid]=json.loads(files['receipt']);d=json.loads(files['metrics_xz'])
  assert h==r['prediction_sha256']==tab[tid]['prediction_sha256']==e['source_prediction_sha256']==d['prediction_sha256'],tid
  rows=json.loads(files['prediction_xz']);keys=[x['image_name'] for x in rows];assert sorted(keys)==ids['test2990']
  t={x['image_name']:x['captions'] for x in rows}
  if not refs:refs=t
  p=pred[tid]={x['image_name']:x['prediction'] for x in rows}
  assert all(type(c)==str and c.strip() for c in p.values())
  summary=dict(task=tid,sha=h,ordered=keys==ids['test2990'],different_refs=sum(t[i]!=refs[i] for i in keys),model=r.get('checkpoint_sha256'),prompt=r.get('load_audit',{}).get('prompt_sha256'),ext=r.get('ext_sha256'),mode=r.get('load_audit',{}).get('model_eval_called'),missing=r.get('load_audit',{}).get('n_missing_keys'),shard=r.get('shard_resume_enabled'))
  for sn,keys in ids.items():
   v=d['splits'][sn];z=v['per_sample_cider'];assert sorted(z)==keys and len(z)==v['n_queries']
   x=np.array([z[i]*100 for i in keys]);assert np.isfinite(x).all() and abs(x.mean()-v['CIDEr_x100'])<.000051,(tid,sn)
   assert float(tab[tid][('' if sn=='test2990' else sn+'_')+'CIDEr_x100'])==v['CIDEr_x100']
   scores[sn][tid]=x;summary[sn]=v['CIDEr_x100']
  runs.append(summary)
 csvout('RUN_CROSSCHECK.csv',runs)
 print('runs',len(runs),{k:dict(Counter(r[k] for r in runs)) for k in ['model','ordered','different_refs','mode','missing','shard']})
 return ids,pred,refs,scores,receipts
def task(db,k,method='original'):
 return ('p0' if method=='original' else 'p1' if method in ('cf','d') else 'p2')+f'__{db}__{method}__k{k}'
F='videoufo_full';M='msrvtt_orig'
def boot(x):
 rng=np.random.default_rng(42)
 v=np.concatenate([x[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(DRAWS//100)])
 b=int(min(sum(v<=0),sum(v>=0)))
 return dict(n=len(x),delta=round(float(x.mean()),6),lo=round(float(np.percentile(v,2.5)),5),hi=round(float(np.percentile(v,97.5)),5),wins=int(sum(x>1e-10)),losses=int(sum(x< -1e-10)),ties=int(sum(abs(x)<=1e-10)),tail=b,p_raw=min(1,2*b/DRAWS),p_plus=min(1,2*(b+1)/(DRAWS+1)))
DRAWS=2000
def contrasts(ids,pred,refs,scores,rec):
 results=[];mech=[];extra=[]
 stop=set('a an the of is in to on with at it and for are by as that this was has from his her he she they their some be being man woman person people someone something video showing shown shows doing there two one'.split())
 words=lambda t:set(re.findall('[a-z]+',t.lower()))-stop
 for sn in ids:
  x=scores[sn];q=ids[sn];c=[]
  def add(label,u,v):c.append(dict(split=sn,test=label,**boot(u-v)))
  def y(db,k,m='original'):return x[task(db,k,m)]
  add('1',y(F,7),y(M,7));add('2',y(F,7)-y(F,5),y(M,7)-y(M,5))
  for db in (F,M):
   for m in ('d','cf'):
    for a,b in [(1,7),(1,3),(3,5),(5,7)]:
     t=boot(y(db,b)-y(db,a)-y(db,b,m)+y(db,a,m))
     if a==1 and b==7 and db==F:add('3_'+m,y(db,b)-y(db,a),y(db,b,m)-y(db,a,m))
     extra.append(dict(split=sn,db=db,method=m,k_from=a,k_to=b,**t))
   for k in (7,5):
    z=[task(db,k,i) for i in ('original','f1_whole_budget','f2a_random_span_seedA','f2b_random_span_seedB','f3_consensus_only','f4_visual_only','f5_qfes_joint')]
    if not all(i in x for i in z):continue
    u,f1,ra,rb,f3,f4,f5=[x[i] for i in z]
    for label,v in [('4',u),('5',(ra+rb)/2),('6',f1),('7_F3',f3),('7_F4',f4)]:add(label+'_'+db+'_k'+str(k),f5,v)
    for i in z[:-1]:
     same=sum(pred[i][j]==pred[z[-1]][j] for j in q)
     print(sn,i,'same vs F5',same) if 'f4_' in i else None
     for r in c:
      if r['test'].startswith('7_F4_'+db+'_k'+str(k)) and 'f4_' in i:r['identical']=same
   if sn!='test2690':continue
   ref={i:words(' '.join(refs[i])) for i in q};df=Counter(w for v in ref.values() for w in v)
   for method in ('original','d','cf'):
    for a,b in [(1,3),(3,5),(5,7),(1,7)]:
     r,s=task(db,a,method),task(db,b,method)
     if not {r,s}<=x.keys():continue
     counts=Counter()
     for i in q:
      g=ref[i];v,w=pred[r][i],pred[s][i];A,B=words(v),words(w);rare={t for t in A&g if df[t]<=len(q)*.01}
      counts.update(dict(changed=int(v!=w),supported=len(A&g),retained=len(A&B&g),lost_rare_n=int(bool(rare-B)),had_rare_n=int(bool(rare)),new_supported=len((B-A)&g),new_outside=len(B-A-g),lost_any=int(bool((A-B)&g)),gain_any=int(bool((B-A)&g)),outside_any=int(bool(B-A-g)),generic_proxy=int(len(B&g)<len(A&g) and len(B)<=len(A)),specific_proxy=int(len(B&g)>len(A&g))))
     mech.append(dict(db=db,method=method,start=a,end=b,**counts,retention=round(counts['retained']/counts['supported'],5),**boot(x[s]-x[r])))
  broad=c.copy()
  for method in ['d','cf']:
   broad.append(dict(split=sn,test='3_msr_'+method,**boot(y(M,7)-y(M,1)-y(M,7,method)+y(M,1,method))))
  for m in [len(c),25,29]:
   peak=0.
   for j,r in enumerate(sorted(broad if m==29 else c,key=lambda r:r['p_plus'])):
    peak=min(1,max(peak,(m-j)*r['p_plus']));r['holm_'+('visible' if m==len(c) else str(m))]=round(peak,6)
  for r in broad:r.setdefault('identical','')
  results+=broad
 csvout('PAIRED_SENSITIVITY'+('_10000' if DRAWS==10000 else '')+'.csv',results)
 if DRAWS==2000:csvout('K_INCREMENT.csv',mech);csvout('DIRECT_INTERACTIONS.csv',extra)
if __name__=='__main__':
 data=inputs(*map(P,sys.argv[1:3]))
 for DRAWS in [2000,10000]:contrasts(*data)
