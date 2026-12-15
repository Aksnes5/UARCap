"""Offline U1 audit. No inference, weight fitting, index access or network."""
import sys,os,json,gzip,re,collections,hashlib
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
d=Path(os.getenv("UARCAP_AUDIT_DATA",out.parents[2]/"auditdata"))
u=d/'u015/research/uarcap_u0_evidence_recovery_20261215'
sys.path.insert(0,str(d/'fix1/research/uarcap_next_method/src'))
sys.modules['torch']=None
from uarcap_next.common.stats_eval import build_frozen_cider_corpus_idf,compute_cider_d_per_sample
for line in (u/'SHA256SUMS.txt').read_text().splitlines():
 h,f=line.split(maxsplit=1)
 assert hashlib.sha256((u/f).read_bytes()).hexdigest()==h
assert hashlib.sha256((d/'trainval15.json').read_bytes()).hexdigest()=='542997a95196eb7983c16860ad416c7b32c6c07236bcf189cbfae904ea2e8335'
j=lambda p:json.loads(p.read_bytes())
A,T=[list(map(json.loads,gzip.open(next(u.glob('*'+k+'*.gz'))))) for k in ['RECOVERED','VIDEO_POOL']]
a=[x for x in A if x['scales']['U1']];t=[x for x in T if x['scales']['U1']]
refs=collections.defaultdict(list)
for x in j(d/'trainval15.json')['sentences']:refs[x['video_id']].append(x['caption'])
C=collections.Counter

V='video_id'
Y='utility_y_cider_x100'
b=collections.defaultdict(list)
for x in a:b[x[V]].append(x)
assert (len(t),len(a))==(709,3150)
pools={'M':'raw_indb_candidates','F':'raw_crossdb_candidates'}
z={}
for k,f in pools.items():
 allrows=[y for row in t for y in row[f]]
 s=np.array([y['sim'] for y in allrows])
 z[k]=dict(n=len(s),low=min(s),high=max(s),mean_words=np.mean([len(y['caption'].split()) for y in allrows]),half_exact=int(sum(s.astype('f2')==s)),six_decimal=int(sum(np.round(s,6)==s)),rank_inversions=sum(y['sim']<w['sim'] for row in t for y,w in zip(row[f],row[f][1:])))
for row in t:
 assert [y['rank'] for y in row[pools['F']]]==list(range(20))
 for x in b[row[V]][1:]:
  match=[(k,y) for k,f in pools.items() for y in row[f] if (y['caption'],y[V],y['rank'])==(x['candidate_text'],x['candidate_video_id'],x['candidate_rank'])]
  assert len(match)==1
  (x['src'],y),=match
  assert abs(x['visual_sim']-y['sim'])<1e-5
  x['score']=y['sim']
# Compare only choices already generated, with deterministic score ties.
strategies={'raw':lambda x:x['score'],'divide_M100':lambda x:x['score']/(100 if x['src']=='M' else 1),'rank20':lambda x:-x['candidate_rank']}
z['sensitivity']={}
for k,fn in strategies.items():
 pairs=[xx[1:] for xx in b.values() if len({w['src'] for w in xx[1:]})==2]
 best=[min(xx,key=lambda x:(-fn(x),x['candidate_rank'],x['slot_index'],x['src'])) for xx in pairs]
 z['sensitivity'][k]=dict(both=len(best),choose_F=sum(x['src']=='F' for x in best),mean=np.mean([x[Y] for x in best]),ties_between_sources=sum(max(fn(x) for x in xx if x['src']=='M')==max(fn(x) for x in xx if x['src']=='F') for xx in pairs))
# Literal English forms, disjoint inventories. No semantic or visual label.
lex={'verb':'walking running dancing swimming playing singing cooking cutting driving riding talking speaking sitting standing jumping moving eating drinking holding wearing showing watching performing fighting throwing flying falling looking making playing writing drawing climbing laughing shooting opening washing pushing lifting kicking pouring putting','object':'dog cat horse ball guitar piano car bike bicycle motorcycle truck train boat camera phone food knife pan bowl water table chair door house tree road street stage room kitchen grass field computer television microphone drum drums shirt hat dress bag toy gun baby child woman man people'}
def ws(s):return set(re.findall('[a-z]+',s.lower()))
z['lexical']={}
for k,words in lex.items():
 vocab=set(words.split())
 for support in (3,5):
  rows=[]
  for row in t:
   counts=C(w for s in refs[row[V]] for w in ws(s)&vocab)
   target={w for w,n in counts.items() if n>=support}
   groups=[ws(y['caption'])&vocab for y in row[pools['F']]]
   g1,g2,g3=[set.union(*a0) for a0 in (groups[:5],groups[5:10],groups[5:])]
   rows.append(dict(target=len(target),hit5=len(target&g1),hit6_10=len(target&g2),hit20=len(target&(g1|g3)),extra6_10=len(target&(g2-g1)),extra6_20=len(target&(g3-g1)),novel6_20=len(g3-g1)))
  z['lexical'][k+str(support)]={c:dict(total=sum(w[c] for w in rows),videos=sum(w[c]>0 for w in rows)) for c in rows[0]}
# Fixed-IDF CIDEr-D is linear across references. Test identity before split.
idf=build_frozen_cider_corpus_idf(refs,list(b))
rng=np.random.default_rng(411215)
R=200
split=collections.defaultdict(list)
unstable=collections.defaultdict(list)
err=0
for i,xx in b.items():
 assert len(refs[i])==20 and xx[0]['action_label']=='keep_original'
 cache={}
 for x in xx:
  s=x['caption']
  if s not in cache:
   cache[s]=np.array([100*compute_cider_d_per_sample({i:s},{i:[w]},video_ids=[i],frozen_idf=idf)[i] for w in refs[i]])
 scores=np.stack([cache[x['caption']] for x in xx])-cache[xx[0]['caption']]
 full=np.array([x[Y] for x in xx])
 err=max(err,float(abs(full-scores.mean(1)).max()))
 assert err<1e-6
 perm=rng.random((R,20)).argsort(axis=1)
 H=scores[:,perm[:,:10]].mean(2)
 J=scores[:,perm[:,10:]].mean(2)
 for n,x in enumerate(xx[1:],1):
  if full[n]>0:
   for group in ['all',x['src']]:
    unstable[group].append(np.mean((H[n]>1e-9)&(J[n]>1e-9)))
 for k,cond in {'all':lambda x:True,'M':lambda x:x['src']=='M','F':lambda x:x['src']=='F','F_equal':lambda x:x['src']=='F' and x['delta_tokens']==0,'F_1_5':lambda x:x['src']=='F' and x['candidate_rank']<5,'F_6_20':lambda x:x['src']=='F' and x['candidate_rank']>=5}.items():
  idx=[0]+[n for n,x in enumerate(xx) if n and cond(x)]
  def test(X,W):return W[idx][np.argmax(np.round(X[idx],9),axis=0),np.arange(R)].mean()
  split[k].append([len(idx)-1,int(len(idx)>1),sum(full[idx]>0),sum(full[idx]<0),max(full[idx]),min(full[idx]),(test(H,J)+test(J,H))/2])
z['positive_stability']={k:dict(n=len(x),mean_both_positive=np.mean(x),below_half=sum(y<.5 for y in x),at_least_90pct=sum(y>=.90 for y in x)) for k,x in unstable.items()}
z['max_error']=err
z['logged']={}
for k,w in split.items():
 m=np.array(w)
 z['logged'][k]=dict(zip(['actions','active','positive','negative'],map(int,m[:,:4].sum(0))),oracle=m[:,4].mean(),worst=m[:,5].mean(),split_select=m[:,6].mean())
z['additional_F_split']=np.mean(np.array(split['all'])[:,6]-np.array(split['M'])[:,6])
for k,f in pools.items():
 z[k]['base_equals_first5']=sum(row['base_captions']==[w['caption'] for w in row[f][:5]] for row in t)
 z[k]['base_overlap_first5']=sum(len(set(row['base_captions'])&{w['caption'] for w in row[f][:5]}) for row in t)
z['matched_F']={}
for k in ('same_slot','same_slot_length','same_slot_base_length'):
 def compatible(x,y):
  if x['slot_index']!=y['slot_index']:return False
  return k=='same_slot' or (x['delta_tokens']==y['delta_tokens'] and (k=='same_slot_length' or x['delta_tokens']==0))
 windows=[[ (x,y) for x in xx[1:] for y in xx[1:] if x['src']==y['src']=='F' and x['candidate_rank']<5<=y['candidate_rank'] and compatible(x,y)] for xx in b.values()]
 z['matched_F'][k]=dict(pairs=sum(map(len,windows)),videos=sum(map(bool,windows)))
groups,idx=np.unique([xx[0]['source_anon_key'] for xx in b.values()],return_inverse=True)
idx=idx.ravel()
size=np.bincount(idx)
diff=np.array(split['all'])[:,6]-np.array(split['M'])[:,6]
tot=np.bincount(idx,weights=diff)
boot=[]
for _ in range(100):
 draws=rng.integers(0,len(groups),(100,len(groups)))
 boot.extend(tot[draws].sum(1)/size[draws].sum(1))
z['additional_F_split_source_percentiles']=np.percentile(boot,[2.5,97.5]).tolist()
(out/'RECHECK.json').write_bytes((json.dumps(z,indent=2,default=int,allow_nan=False)+'\n').encode())
