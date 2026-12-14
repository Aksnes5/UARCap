"""Existing outputs only. Uncorrected paired diagnostics. Reference-free choice features."""
from replay import *
from itertools import combinations,product
from collections import Counter
import zipfile
with zipfile.ZipFile(d/'public14.zip') as f:
 videos={v['video_id']:v['url'] for v in json.loads(f.read('test_videodatainfo.json'))['videos']}
l,ids,pr,refs,scores,rec,checks=load(d/'live14')
z=json.loads((l/'retrieval_case_analysis/ALL_CASES.json').read_bytes())['cases']
K=(1,3,5,7)
def key(db,k,m='original'):
 return ('p0' if m=='original' else 'p1' if m in ['d','cf'] else 'p2' if db in ['M','F'] else 'p3')+'__'+('msrvtt_orig' if db=='M' else 'videoufo_'+('full' if db=='F' else db))+'__'+m+'__k'+str(k)
def tok(t):return re.findall('[a-z]+',t.lower())
def words(t):return set(tok(t))-set('a an in the for is are was there this on into of at by to and with it he she that as his her from some'.split())
def calc(split):
 q=ids[split];S=scores[split]
 return {(b,k):S[key(b,k)] for b in 'MF' for k in K}
def getfeatures(sn,k):
 q=ids[sn]
 m,f=[[pr[key(b,k)][i] for i in q] for b in 'MF']
 # No external video information. Post-generation ceiling probe.
 def stats(h):
  lengths=np.array([len(tok(x)) for x in h]);freq=Counter(h)
  return np.array([[len(tok(x)),len(words(x)),np.log(freq[x]),abs(len(tok(x))-7),int('person' in x or 'someone' in x)] for x in h])
 return np.column_stack((np.ones(len(q)),stats(f)-stats(m),stats(f)+stats(m),[len(words(u)&words(v)) for u,v in zip(m,f)]))
T=calc('test2690');D=calc('dev300');q=ids['test2690'];S=scores['test2690'];N=len(q)
def a(*args):return S[key(*args)]
# Partial source map limited to published cases. Never represent singleton completion as a full URL audit.
urls={i:videos[P(i).stem] for i in q}
devurls={videos[P(i).stem] for i in ids['dev300']}
keep=np.array([urls[i] not in devurls for i in q])
clusters=[urls.get(i,i) for i in q];codes=np.unique(clusters,return_inverse=True)[1].ravel()
print('known',len(set(q)&set(urls)),len(set(clusters)))
def bootmat(n,B):
 rng=np.random.default_rng(42)
 return np.vstack([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(B)]).astype(np.float32)
w=bootmat(N,10000)
def comp(diff):
 u=w@diff.astype(np.float32)/N;sd=np.std(diff,ddof=1);v=diff.mean()
 return dict(delta=v,lo=np.percentile(u,2.5),hi=np.percentile(u,97.5),sd=sd,mde80=2.802*sd/np.sqrt(N),p=min(1.,2*(1+min(sum(u<=0),sum(u>=0)))/10001),wins=int(sum(diff>1e-8)),losses=int(sum(diff< -1e-8)),ties=int(sum(abs(diff)<=1e-8)))
def summary(x):
 return dict(mean=x.mean(),q=np.percentile(x,[0,10,25,50,75,90,95,99,100]).tolist())
best=max(T,key=lambda v:D[v].mean());base=T[best];print('dev choice',best,base.mean())
strong=a('M',7,'d');upper={};cands={};oraw={}
def add(name,arms):
 x=np.array(arms);y=x.max(0);oraw[name]=y
 winners=abs(x-y)<1e-8;single=winners.sum(0)==1
 upper[name]=dict(avg=y.mean(),count=len(x),fixed_means=x.mean(1).tolist(),unique=(winners&single).sum(1).tolist(),ties=int(sum(~single)),gain_over_dev_fixed=comp(y-base),gain_over_D7=comp(y-strong),gain_over_own_best=comp(y-x[x.mean(1).argmax()]))
 if len(x)==2:
  v=x[1]-x[0]
  upper[name].update(second_minus_first=comp(v),positive=summary(v[v>1e-8]),negative=summary(v[v< -1e-8]),gain_distribution=summary(y-base))
for k in K:
 for b in ['10k','50k','100k','250k','500k','F']:add(f'M_{b}_{k}',[T['M',k],a(b,k)])
 for m in ('d','cf'):add('M_'+m+str(k),[T['M',k],a('M',k,m)])
for b in 'MF':
 add(b+'4',[T[b,k] for k in K])
 for i,j in combinations(K,2):add(b+str(i)+str(j),[T[b,i],T[b,j]])
add('both8',list(T.values()))
for k in (5,7):
 for b in 'MF':add(b+'OF4F5_'+str(k),[a(b,k,h) for h in ('original','f4_visual_only','f5_qfes_joint')])
 add('bothOF4F5_'+str(k),[a(b,k,h) for b in 'MF' for h in ('original','f4_visual_only','f5_qfes_joint')])
add('M_fourMatched',[a('M',k,h) for k in (5,7) for h in ('original','d')])
add('Dual_fourMatched',[T[b,k] for b in 'MF' for k in (5,7)])
add('M_eightMatched',[a('M',k,h) for h in ('original','d') for k in K])
extra={};sel=[];per=[dict(id=i) for i in q]
for k in K:
 v=np.maximum(T['F',k]-T['M',k],0)
 counts=np.bincount(codes)
 M=bootmat(len(counts),2000)
 extra[f'partial_cluster_gain_{k}']=np.percentile((M@np.bincount(codes,weights=v))/(M@counts),[2.5,97.5]).tolist()
 del M
for k in K:
 m,f=T['M',k],T['F',k];dv=D['F',k]-D['M',k];x=f-m
 X=getfeatures('dev300',k);U=getfeatures('test2690',k)
 # diagnostic ordinary least squares coefficient from dev only, no model persisted.
 v=U@np.linalg.lstsq(X,dv,rcond=None)[0]
 for name,choice in [('MSR',np.zeros(N)),('FULL',np.ones(N)),('random_expected',np.full(N,.5)),('shorter',U[:,1]<0),('longer',U[:,1]>0),('more_content',U[:,2]>0),('less_generic',U[:,5]<0),('frequency',U[:,3]>0),('dev_OLS',v>0)]:
  y=m+choice*x;mask=abs(x)>1e-8
  sel.append(dict(k=k,rule=name,score=y.mean(),full=choice.mean(),non_tie_accuracy=np.mean(np.where(x[mask]>0,choice[mask],1-choice[mask])),vs_M=m.mean()*0+y.mean()-m.mean(),oracle_capture=(y-m).mean()/np.maximum(x,0).mean(),**comp(y-base)))
 for i,g in enumerate(q):
  per[i].update({str(k)+'_'+b:T[b,k][i] for b in 'MF'})
  per[i].update({str(k)+'_'+b+'_oracle':oraw[f'M_{b}_{k}'][i] for b in ['10k','50k','100k','250k','500k','F']})
  per[i][f'FminusM_{k}']=x[i]
 delta=oraw['M_F_'+str(k)]-oraw['M_d'+str(k)]
 extra['dual_minus_MD_'+str(k)]=comp(delta)
 extra['dual_minus_MCF_'+str(k)]=comp(oraw['M_F_'+str(k)]-oraw['M_cf'+str(k)])
 extra['disjoint_devOLS_'+str(k)]=comp((x*(v>0))[keep]) if keep.all() else dict(n=int(keep.sum()),delta=np.mean((x*(v>0))[keep]),score=np.mean((m+x*(v>0))[keep]))
 extra['dual_minus_M57_'+str(k)]=comp(oraw['M_F_'+str(k)]-oraw['M57'])
 extra['same_text_'+str(k)]=sum(pr[key('M',k)][i]==pr[key('F',k)][i] for i in q)
 extra['top10pct_of_positive_mass_'+str(k)]=np.sort(np.maximum(x,0))[-269:].sum()/np.maximum(x,0).sum()
 extra['exclude_two_'+str(k)]=np.maximum(x,0)[[P(i).stem not in ('video7351','video9586') for i in q]].mean()
for b,c in [('both8','M_eightMatched'),('Dual_fourMatched','M_fourMatched'),('Dual_fourMatched','M4')]:extra[b+'-'+c]=comp(oraw[b]-oraw[c])
for k,v in oraw.items():
 if 'both' in k or 'OF4' in k or k in ('M4','F4','M57','M_eightMatched','M_d5'):
  for i,y in enumerate(v):per[i][k]=y
rows=[];diffs=[]
for b,k in product(['10k','100k','250k','500k','F'],[5,7]):
 y=a(b,k,'f5_qfes_joint');u=a(b,k,'f2a_random_span_seedA');o=a(b,k);diffs.append(y-u)
 rows.append(dict(db=b,k=k,F5=y.mean(),F2A=u.mean(),O=o.mean(),gain5=(y-o).mean(),gain2=(u-o).mean(),**comp(y-u)))
peak=0.
for rank,row in enumerate(sorted(rows,key=lambda x:x['p'])):
 peak=max(peak,min(1,(10-rank)*row['p']));row['holm']=peak
extra['mean10']=comp(np.mean(diffs,0))
extra['F57minusO5']=comp(a('F',7,'f5_qfes_joint')-a('F',5))
for b,k in product('MF',[5,7]):
 for m in ['original','f3_consensus_only','f4_visual_only','F2']:
  u=a(b,k,m) if m!='F2' else (a(b,k,'f2a_random_span_seedA')+a(b,k,'f2b_random_span_seedB'))/2
  extra[b+str(k)+'_F5minus'+m]=comp(a(b,k,'f5_qfes_joint')-u)
table('DUAL_DB_ORACLE_PER_QUERY.csv',per);table('P3_CHECK.csv',rows);table('SELECTION.csv',sel)
save('DUAL_DB_ORACLE_RESULTS.json',dict(sha='bb1ab76996532ab838baeb62465181a50271ab9f',split='test2690',N=N,seed=42,B=10000,dev_choice=best,source_map_cases=len(set(q)&set(urls)),source_clusters=len(set(clusters)),source_cluster_status='Full resampling details in CLUSTER_AND_LEXICAL.json. Secondary partial_cluster_gain is a 2000-draw check on all mapped URLs.',quantiles=[0,10,25,50,75,90,95,99,100],bounds=upper,extra=extra))
print(extra['mean10'])
