"""Existing test2690 per-sample scores only. Shared full endpoint is not independent."""
from u0_recheck import *
import lzma,zipfile
with zipfile.ZipFile(d/'public14.zip') as z:
 raw=z.read('test_videodatainfo.json')
 assert sha(raw)=='1d09999f3d32311063889e8a5f351988a116d58b9dc3c1ed5a5ce90a4ff8d95d'
 sources={x['video_id']:x['url'] for x in json.loads(raw)['videos']}
a=d/'live15/research/uarcap_v3_live_status/public_artifacts';idx=j(a/'index.json')['entries']
def get(k):
 record=idx[k];raw=(a/record['metrics_xz']).read_bytes()
 assert sha(raw)==record['metrics_xz_sha256']
 return json.loads(lzma.decompress(raw))['splits']['test2690']['per_sample_cider']
ids=sorted(get('p0__msrvtt_orig__original__k5'));gr=[sources[P(i).stem] for i in ids]
assert len(ids)==2690 and len(set(gr))==2004
def values(key):
 y=get(key);assert sorted(y)==ids
 return np.array([100*y[i] for i in ids])
def v(c,n,k):
 prefix='p0__' if c=='a' or n=='full' else 'p4a__chain_'+c+'_'
 return values(prefix+'videoufo_'+n+'__original__k'+str(k))
out={}
def add(name,y):out[name]=y
for k in [5,7]:
 M=values('p0__msrvtt_orig__original__k'+str(k));F=v('a','full',k)
 add(f'k{k}_FULL_minus_M',F-M)
 for i,h in [('10k','100k'),('100k','500k'),('500k','full'),('10k','500k'),('10k','full')]:
  mat=np.stack([v(c,h,k)-v(c,i,k) for c in 'abc'])
  for c,y in zip('abc',mat):add(f'k{k}_{h}-{i}_{c}',y)
  add(f'k{k}_{h}-{i}_mean',mat.mean(axis=0))
add('interaction_500k-10k_k5-k7',out['k5_500k-10k_mean']-out['k7_500k-10k_mean'])
add('interaction_FULL-M_k5-k7',out['k5_FULL_minus_M']-out['k7_FULL_minus_M'])
rows=boot(np.stack(list(out.values()),axis=1),gr,list(out))
for row,y in zip(rows,out.values()):
 row.update(wins=int(sum(y>1e-6)),losses=int(sum(y < -1e-6)),gross_gain=np.maximum(y,0).mean(),gross_loss=np.minimum(y,0).mean())
 if row['metric'].endswith(('mean','_M','k7')):print(row['metric'],*(round(row[t],3) for t in ['mean','lo','hi','gross_gain','gross_loss']))
table('SCALE_REPLAY.csv',rows)
