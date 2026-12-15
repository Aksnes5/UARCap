"""Metadata sensitivity using the supplied CPU-only grouping functions, no training."""
from audit_cpu import *
import sys,statistics
sys.path[:0]=[str(d/'fix1/research/uarcap_next_method/src'),str(s/'src')]
sys.modules['torch']=None
from uarcap_next.method_c_mrrb.role_pairs import build_role_binding_pairs,extract_role_tuple
from uarcap_v2.route_n3_ecai.attribution_invariance import build_multiref_equivalence_groups
from uarcap_v2.common.reserve_expansion import build_reserve_source_expansion_manifest
raw=(d/'trainval15.json').read_bytes()
assert sha(raw)=='542997a95196eb7983c16860ad416c7b32c6c07236bcf189cbfae904ea2e8335'
data=json.loads(raw)
z=j(v1/'stage0/SOURCE_SPLIT_MANIFEST.json')
c=z['video_to_cluster'];ids=z['splits_videos']
xy=build_reserve_source_expansion_manifest(z)['tiers_videos']
q=xy['train_2048']
vs={a['video_id']:a for a in data['videos']}
assert set(vs)==set(c)
res={'metadata_sha':sha(raw),'sources_match':sum(c[i]=='CLUSTER::YT::'+v['url'].split('v=')[-1].split('&')[0] for i,v in vs.items()),'n_videos':len(vs),'n_sentences':len(data['sentences'])}
refs=collections.defaultdict(list)
for row in data['sentences']:refs[row['video_id']].append(row['caption'])
def profile(seq):
 return {'n':len(seq),'sources':len({c[x] for x in seq}),'videos':len(set(seq)),'original_split':dict(collections.Counter(vs[x]['split'] for x in seq)),'from_initial':sum(x in set(xy['train_512']) for x in seq)}
res['splits']={k:profile(a) for k,a in ids.items()}
for b in ('train_1024','train_2048'):
 rows=xy[b];pairs=[(rows[i],rows[i+1]) for i in range(256)]
 def jac(x,y):
  a,b=[set(re.findall('[a-z]+',refs[k][0].lower()))-set('man woman people is a an the are on in and with of to at'.split()) for k in (x,y)]
  return len(a&b)/max(1,len(a|b))
 def measure(p):
  vv=[jac(x,y) for x,y in p]
  return {'mean':statistics.mean(vv),'zero':vv.count(0),'common_category':sum(vs[x]['category']==vs[y]['category'] for x,y in p)}
 rand=random.Random(42);control=[]
 for _ in range(1000):
  p=[]
  for x,_ in pairs:
   y=rand.choice(rows)
   while c[y]==c[x]: y=rand.choice(rows)
   p.append((x,y))
  control.append(measure(p))
 res[b]={'anchors':profile(rows[:256]),'positive':measure(pairs),'random_mean':{k:statistics.mean(a[k] for a in control) for k in control[0]},'random_band':{k:[sorted(a[k] for a in control)[i] for i in (24,974)] for k in control[0]}}
for name,seq in [('C0v1',ids['train_512']),('C0v2',q)]:
 x=build_role_binding_pairs(seq,refs,c,min_ref_support=2,min_clean_sources_gate=256,max_pairs_per_video=2)
 pairs=x['pairs'];n=len(pairs)
 y={k:x[k] for k in ['n_pairs','n_unique_independent_sources','n_videos_with_supported_role','relation_kind_counts']}
 y['first_32_action_types']=len({a.role_a.action for a in pairs[:32]})
 y['used_action_types']=len({a.role_a.action for a in pairs[:1200]})
 y['all_action_types']=len({a.role_a.action for a in pairs})
 y['used_head']=profile([u for a in pairs[:1200] for u in [a.video_v,a.video_u]])
 y['used_relations']=dict(collections.Counter(a.pair_relation_kind for a in pairs[:1200]))
 y['top_action_share']=max(collections.Counter(a.role_a.action for a in pairs[:1200]).values())/min(n,1200)
 p=list(range(n));random.Random(42).shuffle(p)
 partner=[a if a!=i else (a+1)%n for i,a in enumerate(p)]
 y['random_partner_same_source']=sum(c[pairs[i].video_v]==c[pairs[u].video_u] for i,u in enumerate(partner[:1200]))
 y['random_partner_same_action']=sum(pairs[i].role_a.action==pairs[u].role_b.action for i,u in enumerate(partner[:1200]))
 res[name]=y
g=build_multiref_equivalence_groups(q,refs,c)['groups']
res['N3']={'all':profile([x.video_id for x in g]),'used':profile([x.video_id for x in g[:400]]),'different_direction_token':sum(extract_role_tuple(a.captions[0]).direction!=extract_role_tuple(a.captions[1]).direction for a in g[:400])}
res['N2']=profile(q[:345])
res['N2_N3_video_overlap']=len(set(q[:345])&{x.video_id for x in g[:400]})
res['C1_N2_video_overlap']=len({v for p in pairs[:1200] for v in [p.video_u,p.video_v]} & set(q[:345]))
for k,seq in {'c1':[t for a in pairs[:1200] for t in (a.caption_a,a.caption_b)],'n3':[a.captions[0] for a in g[:400]],'n2':[refs[x][0] for x in q[:345]]}.items():
 res[k+'_format']=dict(n=len(seq),ends_with_punctuation=sum(bool(re.search(r'[.?!]$',t.strip())) for t in seq),mean_words=statistics.mean(len(t.split()) for t in seq))

res['C1_N3_video_overlap']=len({v for p in pairs[:1200] for v in [p.video_u,p.video_v]} & {x.video_id for x in g[:400]})
res['idf_sha_match']=sha(json.dumps(sorted(ids['train_512']),separators=(',',':')).encode())==j(v1/'task_receipts/b1_probe_96.json')['frozen_idf_corpus_sha256']
save('TRAINING_METADATA_CHECK.json',res)
print(res)
