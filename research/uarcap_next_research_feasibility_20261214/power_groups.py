from replay import *
import zipfile,math
with zipfile.ZipFile(d/'public14.zip') as z:
 url={x['video_id']:x['url'] for x in json.loads(z.read('test_videodatainfo.json'))['videos']}
q=[a['id'] for a in csv.DictReader((out/'DUAL_DB_ORACLE_PER_QUERY.csv').open())]
l=d/'live14/research/uarcap_v3_live_status/public_artifacts'
index=json.loads((l/'index.json').read_bytes())['entries']
import lzma
def score(k):
 d=json.loads(lzma.decompress((l/index[k]['metrics_xz']).read_bytes()))['splits']['test2690']['per_sample_cider']
 return np.array([d[i]*100 for i in q])
c=np.unique([url[P(x).stem] for x in q],return_inverse=True)[1].ravel()
def uncertainty(y):
 se=(np.bincount(c,weights=y-y.mean())**2).sum()**.5/len(c)
 return se*np.sqrt(len(c))
rows=[];power=[]
for db in ['msrvtt_orig','videoufo_full']:
 val=lambda k,m='original':score(('p0' if m=='original' else 'p2')+'__'+db+'__'+m+'__k'+str(k))
 f=val(7,'f5_qfes_joint');a=val(7,'f2a_random_span_seedA');b=val(7,'f2b_random_span_seedB')
 y=val(7);z=val(5)
 for label,mask in [('k7_lower',y<z-1e-8),('k7_higher',y>z+1e-8),('tie',abs(y-z)<=1e-8),('all',np.ones(len(y),bool))]:
  rows.append(dict(db=db,posthoc=label,n=int(mask.sum()),f5_vs_orig7=(f-y)[mask].mean(),random_vs_orig7=((a+b)/2-y)[mask].mean(),f5_vs_random=(f-(a+b)/2)[mask].mean(),f5_vs_orig5=(f-z)[mask].mean()))
 if db=='msrvtt_orig':m=z
 for label,g in [('f5_minus_random',f-(a+b)/2),('original5_minus_m5',z-m),('k7_minus_k5',y-z)]:
  if not g.any():continue
  sd=uncertainty(g)
  power.append(dict(db=db,contrast=label,sd=g.std(ddof=1),cluster_equiv=sd,**{'mde'+str(n):2.802*sd/np.sqrt(n) for n in (300,670,2690)},**{'n'+str(t):math.ceil((2.802*sd/t)**2) for t in (.5,1,2)}))
table('POWER.csv',power);table('BUDGET_STRATA.csv',rows)
