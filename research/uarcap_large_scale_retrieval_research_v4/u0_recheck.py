"""Audit only. Reads delivered tables & public annotations. No model, no indexing or training."""
from pathlib import Path as P
import json,csv,gzip,hashlib,re,collections,itertools,sys
import numpy as np
r=P(__file__).resolve().parent
d=r.parents[2]/'auditdata'
u=d/'u015/research/uarcap_u0_evidence_recovery_20261215'
j=lambda f:json.loads(f.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
C=collections.Counter
def save(fn,x): (r/fn).write_bytes((json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def table(fn,a):
 with (r/fn).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,a[0].keys(),lineterminator='\n');w.writeheader();w.writerows(a)
def summary(x):
 a=np.array(x)
 return dict(n=len(a),mean=float(a.mean()),positive=int(sum(a>0)),negative=int(sum(a<0)),q=np.percentile(a,[0,10,25,50,75,90,100]).tolist())
def boot(mat,groups,keys):
 a=np.array(mat,float)
 if a.ndim==1:a=a[:,None]
 ids,c=np.unique(groups,return_inverse=True);c=c.ravel()
 n=len(ids);counts=np.bincount(c)
 sums=np.stack([np.bincount(c,weights=v) for v in a.T],axis=1)
 rng=np.random.default_rng(151204);out=[]
 for _ in range(100):
  b=rng.integers(n,size=(100,n))
  out.append(sums[b].sum(axis=1)/counts[b].sum(axis=1)[:,None])
 ci=np.percentile(np.vstack(out),[2.5,97.5],axis=0)
 return [dict(metric=k,n=len(a),sources=n,mean=a[:,i].mean(),lo=ci[0,i],hi=ci[1,i],source_macro=(sums[:,i]/counts).mean()) for i,k in enumerate(keys)]
if __name__=='__main__':
 for line in (u/'SHA256SUMS.txt').read_text().splitlines():
  h,f=line.split(maxsplit=1);assert sha((u/f).read_bytes())==h
 for f in u.glob('*.json'):j(f)
 A,T=[list(map(json.loads,gzip.open(next(u.glob('*'+k+'*.gz'))))) for k in ['RECOVERED','VIDEO_POOL']]
 cov=j(u/'U0_ACTION_COVERAGE_BY_SCALE.json')['scales'];base=j(u/'U0_BASELINE_REPLAY.json')['scales']
 cal=j(u/'U0_CALIBRATOR_SEED42_STATES.json')
 Y='utility_y_cider_x100';V='video_id';S='source_anon_key';L='action_label';K='keep_original'
 z=j(next((d/'res1').rglob('SOURCE_SPLIT_MANIFEST.json')))
 src=z['video_to_cluster'];spl={i:k for k,li in z['splits_videos'].items() for i in li}
 assert all(sha(src[x[V]].encode())[:16]==x[S] for x in A+T)
 assert len({x['cache_key'] for x in A})==len(A)==7980 and all(x['cache_file_exists'] for x in A)
 B=collections.defaultdict(list)
 for x in A:B[x[V]].append(x)
 assert len(T)==len(B)==5539
 for t in T:
  li=B[t[V]];assert [x[L] for x in li]==t['selected_action_labels'] and li[0][L]==K and li[0][Y]==0
  assert all(x['scales']==t['scales'] and x['raw_candidate_pool_present']==t['pool_presence'] for x in li)
  assert t['base_captions']==li[0]['new_evidence']
  if not t['scales']['U1']:assert len(li)==1 and not any(t['pool_presence'].values())
 out={}
 for k in ['U1','U2','U3']:
  a=[x for x in A if x['scales'][k]];t=[x for x in T if x['scales'][k]]
  y=np.array([x[Y] for x in a]);fold=np.array([x['fold_by_scale'][k] for x in a])
  assert len({(x[S],x['fold_by_scale'][k]) for x in a})==len({x[S] for x in a})
  preds=[np.zeros_like(y)]+[np.array([fn(y[fold!=f]) for f in range(5)])[fold] for fn in (np.mean,np.median)]
  mae=[float(np.mean(abs(y-q))) for q in preds]
  assert np.allclose(mae,[base[k][p]['mae_all'] for p in ('zero_prediction_mae','oof_fold_mean_baseline','oof_fold_median_baseline')],atol=1e-7)
  pairs=sum(abs(x[Y]-w[Y])>1e-4 for i in t for x,w in itertools.combinations(B[i[V]],2))
  assert pairs==cov[k]['n_pairwise_training_pairs']==1496
  out[k]=dict(rows=len(a),videos=len(t),sources=len({x[S] for x in a}),pairs=pairs,no_pool=sum(not any(x['pool_presence'].values()) for x in t),mae_zero_mean_median=mae,reported=next(v['state']['mean_abs_residual'] for n,v in cal.items() if k.lower() in n))
 a=[x for x in A if x['scales']['U1']];t={x[V]:x for x in T if x['scales']['U1']}
 b={i:B[i] for i in t};N=[x for x in a if x[L]!=K]
 assert set(t)==set(z['splits_videos']['train_512'])
 refs=collections.defaultdict(list)
 assert sha((d/'trainval15.json').read_bytes())=='542997a95196eb7983c16860ad416c7b32c6c07236bcf189cbfae904ea2e8335'
 for row in j(d/'trainval15.json')['sentences']:refs[row[V]].append(row['caption'])
 sys.path.insert(0,str(d/'fix1/research/uarcap_next_method/src'));sys.modules['torch']=None
 from uarcap_next.common.stats_eval import build_frozen_cider_corpus_idf,compute_cider_d_per_sample
 from uarcap_next.common.evcap_bridge import extract_content_words
 idf=build_frozen_cider_corpus_idf(refs,list(t))
 toks=lambda s:set(extract_content_words(s))
 keys=['in_db','cross_db']
 raw=lambda row,k:row['raw_'+k.replace('_','')+'_candidates']
 def classify(x):
  opts=[k for k in keys if any(y['caption']==x['candidate_text'] and y[V]==x['candidate_video_id'] and y['rank']==x['candidate_rank'] for y in raw(t[x[V]],k))]
  assert len(opts)==1,(x[V],opts)
  return opts[0]
 for x in N:
  x['origin']=classify(x);i=x[V]
  assert x['pool_source'] in [x['origin'],'random_equal_budget']
  assert x['delta_tokens']==x['new_prompt_tokens']-x['orig_prompt_tokens']<=0
  assert [j0 for j0,(f1,f2) in enumerate(zip(b[i][0]['new_evidence'],x['new_evidence'])) if f1!=f2]==[x['slot_index']]
  x['novelty']=x['features'][11];x['slot_redundancy']=x['features'][15];x['other_overlap']=x['features'][14]
  x['changed']=int(x['caption'].strip()!=b[i][0]['caption'].strip())
  x['words']=len(x['candidate_text'].split())
  x['new_support']=len((toks(x['candidate_text'])-set().union(*map(toks,t[i]['base_captions']))) & set().union(*map(toks,refs[i])))
 def scores(i,s):
  return [100*compute_cider_d_per_sample({i:x['caption']},{i:s},video_ids=[i],frozen_idf=idf)[i] for x in b[i]]
 err=[];half=[]
 for i in b:
  h=scores(i,refs[i]);odd=scores(i,refs[i][::2]);even=scores(i,refs[i][1::2])
  for m,x in enumerate(b[i]):
   err.append(abs(h[m]-h[0]-x[Y]))
   if m and x['changed']:half.append([x[Y],odd[m]-odd[0],even[m]-even[0]])
 y,h1,h2=np.array(half).T
 out['ref']=dict(max_abs_error=max(err),diff_gt_1e6=int(sum(e>1e-6 for e in err)),n_changed=len(y),same_sign=int(sum(h1*h2>0)),opposite=int(sum(h1*h2<0)),both_pos=int(sum((h1>0)&(h2>0))),pos_both_negative=int(sum((h1<0)&(h2<0)&(y>0))))
 out['pool']={}
 for k in keys:
  R=[x for row in t.values() for x in raw(row,k)]
  assert all(len(raw(row,k))==row['raw_pool_counts'][k] for row in t.values())
  stats=[row['candidate_bundle_stats'] for row in t.values()]
  orig=[x for x in N if x['origin']==k]
  out['pool'][k]=dict(raw=len(R),words=summary([len(x['caption'].split()) for x in R]),sim=summary([x['sim'] for x in R]),balanced=sum(x['n_'+k.replace('_','')+'_candidates_used'] for x in stats),legal=summary([x['n_legal_'+k+'_moves'] for x in t.values()]),unverified=sum(x[k.replace('_','')+'_source_filter']['n_unverified_external'] for x in stats),selected=len(orig),selected_unique=len({(x[V],x['candidate_video_id'],x['candidate_text']) for x in orig}),selected_words=summary([x['words'] for x in orig]),donor_splits=C(spl.get(x['candidate_video_id'],'outside') for x in orig),selected_equal=sum(x['delta_tokens']==0 for x in orig))
 out['external_id_matches']=dict(query=sum(y[V].split('.')[0]==src[i].split('::')[-1] for i,row in t.items() for y in raw(row,keys[1])),any_msr=0)
 known={v.split('::')[-1] for v in src.values()}
 out['external_id_matches']['any_msr']=sum(y[V].split('.')[0] in known for row in t.values() for y in raw(row,keys[1]))
 out['base_verification']=dict(any_own_ref=sum(any(c in refs[i] for c in row['base_captions']) for i,row in t.items()),raw_in_ids_splits=C(spl.get(x[V],'unknown') for row in t.values() for x in raw(row,'in_db')))
 out['label_origin']=C(x[L]+'|'+x['origin'] for x in N)
 out['delta_exact']=C(x[L] for x in N if x['delta_tokens']==0)
 out['lexical']={}
 for k in keys:
  info=[]
  for i,row in t.items():
   base_words=set().union(*map(toks,row['base_captions']));rw=set().union(*map(toks,refs[i]))-base_words
   sets=[set().union(*(toks(x['caption']) for x in raw(row,n)))&rw for n in keys]
   p=keys.index(k);info.append([len(sets[p]),len(sets[p]-sets[1-p])])
  out['lexical'][k]=[summary(z0) for z0 in zip(*info)]

 def hist(seq):return dict(sorted(C(seq).items()))
 rows=[];cmp=[];by=[];groups=[];twins=[];top=collections.Counter();ids=[]
 for i,li in b.items():
  nk=li[1:];gz=li[0][S];groups.append(gz)
  best=max(x[Y] for x in li);worst=min(x[Y] for x in li)
  top[gz]+=best
  sets=[[x for x in nk if x['origin']==k] for k in keys]
  m,f=[max([0]+[x[Y] for x in z0]) for z0 in sets]
  nout=len({x['caption'].strip() for x in li})
  dist=len({x['caption'].strip() for x in nk})
  rows.append(dict(video=i,n_actions=len(li),n_out=nout,n_nonkeep_out=dist,oracle=best,worst=worst,best_including_keep_M=m,best_including_keep_F=f))
  by.append([best,worst,m,f,best-m,best-f,int(best>0),int(worst<0),int(nout>1)])
  v1,v2=[[x for x in nk if x[L]==label] for label in ['in_db_swap','cross_db_swap']]
  if v1 and v2:
   p,q=v1[0],v2[0];ids.append(gz)
   cmp.append([p[Y],q[Y],q[Y]-p[Y],max(q[Y],0)-max(p[Y],0),max(q[Y]-max(0,p[Y]),0),max(p[Y]-max(0,q[Y]),0),int(q[Y]>0>=p[Y]),int(p[Y]>0>=q[Y])])
   twins.append([p['delta_tokens']==q['delta_tokens'],p['slot_index']==q['slot_index'],p['orig_prompt_tokens']==q['new_prompt_tokens']==p['new_prompt_tokens']])
 table('VIDEO_BOUNDS.csv',rows)
 info=boot(by,groups,['best','worst','M_plus_keep','F_plus_keep','add_F','add_M','any_positive','any_loss','any_change'])
 metrics=['M','F','F-M','Fpos-Mpos','F_increment','M_increment','F_only_positive','M_only_positive']
 for typ,cond in [('paired',np.ones(len(cmp),bool)),('equal_tokens',np.array(twins)[:,0]),('equal_slot',np.array(twins)[:,1]),('equal_both',np.array(twins)[:,:2].all(axis=1)),('both_delta0',np.array(twins)[:,2])]:
  if sum(cond):info+=boot(np.array(cmp)[cond],np.array(ids)[cond],[typ+'_'+z0 for z0 in metrics])
 table('PAIRED_OPPORTUNITY.csv',info)
 srcpos=[s for s,p in top.items() if p>0]
 out['concentration']=dict(source_positive=len(srcpos),source_changed=len({x[S] for x in N if x['changed']}),source_losses=len({x[S] for x in N if x[Y]<0}),both_sign=sum(z0[0]>0>z0[1] for z0 in by),positive_in_and_out=sum(z0[2]>0 and z0[3]>0 for z0 in by),top_shares={k:sum(sorted(top.values(),reverse=True)[:k])/sum(top.values()) for k in [1,5,10,26,52]},remove_top10=(sum(top.values())-sum(sorted(top.values(),reverse=True)[:10]))/sum(s not in dict(top.most_common(10)) for s in groups))
 nkpairs=[(x,w) for li in b.values() for x,w in itertools.combinations(li[1:],2)]
 out['duplicates']=dict(all_hist=hist(x['n_out'] for x in rows),nonkeep_hist=hist(x['n_nonkeep_out'] for x in rows),pairs=len(nkpairs),same=sum(x['caption'].strip()==w['caption'].strip() for x,w in nkpairs),both_keep=sum(x['changed']==w['changed']==0 for x,w in nkpairs),same_candidate=sum(x['candidate_text']==w['candidate_text'] for x,w in nkpairs),distinct_total=sum(x['n_out'] for x in rows),unique_nonkeep=sum(x['n_nonkeep_out'] for x in rows),both_actions=hist(len(z0)-1 for z0 in b.values()),tied_videos=sum(x['n_nonkeep_out']<x['n_actions']-1 for x in rows))
 out['policies']={}
 for v0 in ['text_similarity_to_slot','text_similarity_to_any_base','visual_sim','visual_coverage_score','uniform42','uniform_expectation']:
  rng=np.random.default_rng(42);Y0=[];choice=[]
  for li in b.values():
   nk=li[1:]
   if not nk:Y0.append(0);continue
   if v0=='uniform_expectation':Y0.append(np.mean([x[Y] for x in nk]));continue
   h=nk[rng.integers(len(nk))] if v0=='uniform42' else max(nk,key=lambda x:x[v0])
   Y0.append(h[Y]);choice.append(h['origin'])
  out['policies'][v0]=dict(boot(Y0,groups,[v0])[0],chosen=C(choice))
 def rank(x):
  vals,ind,cnt=np.unique(x,return_inverse=True,return_counts=True)
  return (np.cumsum(cnt)-cnt*.5)[ind.ravel()]
 def corr(x,y):
  if min(np.std(x),np.std(y))<1e-10:return ''
  return float(np.corrcoef(x,y)[0,1])
 histo=[];cor=[]
 for typ in ['all']+keys+sorted({x[L] for x in N}):
  seq=[x for x in N if typ in ['all',x['origin'],x[L]]]
  q=summary([x[Y] for x in seq]);qq=q.pop('q')
  histo.append(dict(kind=typ,**q,videos=len({x[V] for x in seq}),zero=len(seq)-q['positive']-q['negative'],min=qq[0],p10=qq[1],median=qq[3],p90=qq[5],max=qq[-1],equal_token=sum(x['delta_tokens']==0 for x in seq)))
  for key in ['visual_sim','text_similarity_to_slot','text_similarity_to_any_base','novelty','slot_redundancy','other_overlap','candidate_rank','delta_tokens','new_support']:
   rr=rank([x[key] for x in seq]);y=np.array([x[Y] for x in seq]);ix=(y!=0)
   W=np.array([[x[key],x[Y]] for x in seq]);_,ixv=np.unique([x[V] for x in seq],return_inverse=True);ixv=ixv.ravel()
   w=W-np.stack([np.bincount(ixv,weights=q0)/np.bincount(ixv) for q0 in W.T],axis=1)[ixv]
   cor.append(dict(group=typ,feature=key,n=len(y),rho=corr(rr,rank(y)),rho_change=corr(rr,rank(ix)),n_changed=int(ix.sum()),rho_conditional=corr(rank(rr[ix]),rank(y[ix])) if sum(ix)>1 else '',within_video_r=corr(*w.T)))
 table('ACTIONS.csv',histo);table('ASSOCIATIONS.csv',cor)
 save('U0_NUMBERS.json',out)
 print(out['ref'],out['policies'],out['label_origin'])
