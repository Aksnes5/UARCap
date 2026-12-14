from replay import *
import zipfile,subprocess,collections,itertools
from collections import Counter
from PIL import Image
l,ids,pr,refs,scores,rec,checks=load(d/'live14')
q=ids['test2690'];dv=ids['dev300'];z=json.loads((l/'retrieval_case_analysis/ALL_CASES.json').read_bytes())['cases']
zipfile0=d/'public14.zip'
with zipfile.ZipFile(zipfile0) as f:meta=json.loads(f.read('test_videodatainfo.json'))
vv={x['video_id']:x for x in meta['videos']};rr=collections.defaultdict(list)
for x in meta['sentences']:rr[x['video_id']].append(x['caption'])
def eq(x):return str(x).strip().lower()
def url(i):return vv[P(i).stem]['url'].split('v=')[-1].split('&')[0]
assert set(vv)==set(P(i).stem for i in refs)
match=sum(Counter(map(eq,rr[P(i).stem]))==Counter(map(eq,x)) for i,x in refs.items())
assert all(vv[x['video_id']]['url']==x['official_video_metadata']['url'] for x in z)
a=set(map(url,q));b=set(map(url,dv))
external=json.loads(subprocess.check_output(['git','--no-lazy-fetch','show','bb1ab76:external/external_test_top20.json']))
assert set(external)==set(refs)
full=Counter(row.split('\t')[1] for row in (d/'ready/manifests/clips_full.tsv').read_text(encoding='utf8').splitlines()[1:])
same=[i for i in q if url(i) in b]
def overlap(i,g):
 u,v=vv[P(i).stem],vv[P(g).stem];return min(x['end time'] for x in [u,v])>max(x['start time'] for x in [u,v])
out0=dict(metadata_zip_sha256=hashlib.sha256(zipfile0.read_bytes()).hexdigest(),refs_equal_unordered=match,official_count=len(vv),source_count=len(a|b),test_sources=len(a),dev_sources=len(b),shared=len(a&b),test_shared=len(same),dev_shared=sum(url(i) in a for i in dv),overlapping_pairs=sum(overlap(i,g) for i in same for g in dv if url(i)==url(g)),full_sources=len(full),full_count=sum(full.values()),common_full=len((a|b)&full.keys()),test_common_full=sum(url(i) in full for i in q),archive_self_hits=sum(any(url(i)==c.split('.')[0] for x in arr for c in x['clip_ids']) for i,arr in external.items()),archive_raw_matches40=sum([h['caption'] for h in x['retrieval']['videoufo']['raw_top20']]==[h['caption'] for h in external[x['query_video_image_key']]] for x in z))
print(out0,flush=True)
def tokens(t):return set(re.findall('[a-z]+',t.lower()))-set('a an in the for is are was there this on into of at by to and with it he she that as his her from some'.split())
def union(arr):return set().union(*(tokens(x) for x in arr))
df=Counter(w for x in refs.values() for w in union(x))
tags={'subject':'person man woman boy girl child people lady president','object':'robot arm can paint camel llama paper sword ball bag car dog cat','action':'playing making punching hitting walking talking speaking dancing folding petting riding moving','scene':'kitchen room street beach laboratory field stage court park','attribute':'red white green yellow black purple blue brown small large'}
save('LEXICON.json',tags)
rows=[]
for k in [5,20]:
 for x in z:
  m,v=[x['retrieval'][h]['reranked_top20'][:k] for h in ['msrvtt','videoufo']]
  D,E=[[w['caption'] for w in arm] for arm in (m,v)]
  u,t=union(D),union(E);gt=union(x['official_gt_captions']);inter=u&t
  s=dict(id=x['video_id'],k=k,nM=len(m),nF=len(v),shared=len(inter&gt),onlyM=len((u-t)&gt),onlyF=len((t-u)&gt),outsideM=len(u-gt),outsideF=len(t-gt),rareF=sum(df[w]<=10 for w in (t-u)&gt),rareM=sum(df[w]<=10 for w in (u-t)&gt),same_text=bool(set(map(eq,D))&set(map(eq,E))),near=any(len(tokens(e)&tokens(f))/max(1,len(tokens(e)|tokens(f)))>=.8 for e in D for f in E))
  for h,words in tags.items():
   tag=set(words.split());s[h+'_M']=len((u-t)&gt&tag);s[h+'_F']=len((t-u)&gt&tag);s[h+'_disjoint']=bool(u&tag and t&tag and not inter&tag)
  for label,items in [('M',[f for y in m for f in y['source_video_paths']]),('F',[f.split('.')[0] for y in v for f in y['clip_ids']])]:s['repeat_'+label]=len(set(items))<len(items)
  rows.append(s)
table('CASE_COVERAGE.csv',rows)
for im in (l/'retrieval_case_analysis/keyframes').glob('*.jpg'):
 with Image.open(im) as a0:a0.load()
out0['selected40_sums']={k:{field:sum(w[field] for w in rows if w['k']==k) for field in rows[0] if field not in ['id','k']} for k in [5,20]}
scores0=scores['test2690']
def get(m,k):return scores0[f'p0__{m}__original__k{k}']
def run(mask):
 idx=np.where(mask)[0];uc,c=np.unique([url(q[i]) for i in idx],return_inverse=True);c=c.ravel();n=len(uc);count=np.bincount(c)
 rng=np.random.default_rng(42)
 W=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(10000)],dtype=np.float32);den=W@count
 def boot(v):
  v=v[idx];s=W@np.bincount(c,weights=v)/den
  return [v.mean(),*np.percentile(s,[2.5,97.5])]
 res=dict(n=len(idx),groups=n)
 for k in [1,3,5,7]:
  m=get('msrvtt_orig',k);f=get('videoufo_full',k);md=scores0[f'p1__msrvtt_orig__d__k{k}']
  res[k]=dict(F_minus_M=boot(f-m),gain=boot(np.maximum(f-m,0)),dual_minus_MD=boot(np.maximum(f,m)-np.maximum(m,md)))
 return res
out0['all']=run([True]*len(q));out0['disjoint']=run([url(i) not in b for i in q]);out0['disjoint_full']=run([url(i) not in b and url(i) not in full for i in q])
save('CLUSTER_AND_LEXICAL.json',out0)
