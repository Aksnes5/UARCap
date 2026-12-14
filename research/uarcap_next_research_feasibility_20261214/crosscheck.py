from replay import *
from collections import Counter
import zipfile,subprocess
from PIL import Image
l=d/'live14/research/uarcap_v3_live_status'
p=d/'prod14/audit_deliveries/audit_bundle_20261213T095451Z'
o=d/'off14/research/uarcap_v3_offline_development'
j=lambda f:json.loads(f.read_bytes())
res={}
for root in [l,p,o,l/'retrieval_case_analysis']:
 results=Counter();issues={}
 for line in (root/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
  h,f=line.split(maxsplit=1);raw=(root/f).read_bytes();digest=lambda b:hashlib.sha256(b).hexdigest()
  mode='exact' if digest(raw)==h else 'CRLF' if digest(raw.replace(b'\n',b'\r\n'))==h else 'unresolved'
  if mode!='exact':issues[f]=[mode,h,digest(raw)]
  results[mode]+=1
 res[root.name]=dict(count=results,exceptions=issues)
a=j(r:=out/'DUAL_DB_ORACLE_RESULTS.json')
with zipfile.ZipFile(d/'public14.zip') as z:
 data=json.loads(z.read('test_videodatainfo.json'))
v={x['video_id']:x for x in data['videos']}
pairs=j(o/'CROSS_SPLIT_FULL_SOURCE_AUDIT.json')['confirmed_4_pair_media_results']
for x in pairs:
 for k in ('test','dev'):
  e=x[k+'_meta'];assert all(v[x[k+'_video']][name]==e[name] for name in ['url','start time','end time'])
ids=[P(x['id']).stem for x in csv.DictReader((out/'DUAL_DB_ORACLE_PER_QUERY.csv').open())]
groups=np.unique([v[i]['url'] for i in ids],return_inverse=True)[1].ravel()
def score(t):
 k=j(l/'public_artifacts/index.json')['entries'][t]
 data=json.loads(__import__('lzma').decompress((l/'public_artifacts'/k['metrics_xz']).read_bytes()))
 y={P(k).stem:a*100 for k,a in data['splits']['test2690']['per_sample_cider'].items()}
 return np.array([y[i] for i in ids])
m=score('p0__msrvtt_orig__original__k5');f=score('p0__videoufo_full__original__k5')
dif=f-m;u=np.maximum(dif,0);loss=np.maximum(-dif,0);rows=[]
for target in [0,.5,1,2]:
 rows.append(dict(target=target,required_symmetric_value_accuracy=(target+loss.mean())/abs(dif).mean(),perfect_gain_capture=target/u.mean(),when_harm_capture_10pct=(target+.1*loss.mean())/u.mean()))
res['value_frontier']=rows
g=np.bincount(groups);rng=np.random.default_rng(42);W=np.array([np.bincount(rng.integers(len(g),size=len(g)),minlength=len(g)) for _ in range(10000)],dtype=np.float32);den=W@g
def boot(y):
 r=W@np.bincount(groups,weights=y)/den
 return [y.mean(),*np.percentile(r,[2.5,97.5])]
res['cluster_oracle_minus_MCF5']=boot(u-np.maximum(score('p1__msrvtt_orig__cf__k5')-m,0))
res['cluster_oracle_minus_D7']=boot(m+u-score('p1__msrvtt_orig__d__k7'))
rows=list(csv.DictReader((out/'P3_CHECK.csv').open()))
dd=[]
for x in rows:
 key=('p2__videoufo_full' if x['db']=='F' else 'p3__videoufo_'+x['db'])+'__'
 dd.append(score(key+'f5_qfes_joint__k'+x['k'])-score(key+'f2a_random_span_seedA__k'+x['k']))
res['cluster_mean10']=boot(np.mean(dd,axis=0))
res['cluster_p3']=list(map(boot,dd))
res['known_source_pairs']=len(pairs)
res['score_noise_sensitivity']={sd:sd/np.sqrt(np.pi) for sd in [1,2,5,10]}
save('CHECKS_AND_FRONTIERS.json',res)
print(res['value_frontier'],res['cluster_mean10'],res['cluster_oracle_minus_MCF5'],res['cluster_oracle_minus_D7'])
