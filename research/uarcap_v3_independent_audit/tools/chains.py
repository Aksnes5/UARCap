"""Regenerate clip membership using metadata in clips_full.tsv. Compare overlap with Chain A. No caption inputs or inference."""
from recheck import *
import itertools
from collections import defaultdict
root=P(sys.argv[1]);m=root/'manifests';q=root/'research/uarcap_query_guided_selection'
sys.path.insert(0,str(q/'src'))
from uarcap_qfes.nested_manifests import build_seeded_topic_orders,allocate_proportional_largest_remainder
def rows(k):
 with (m/f'clips_{k}.tsv').open(encoding='utf8') as f:
  next(f)
  for row in f:yield row.rstrip('\r\n').split('\t')
prev=set();result={'chain_A':{}}
for k in ['10k','50k','100k','250k','500k','full']:
 ids={c for c,s,t in rows(k)}
 result['chain_A'][k]=dict(n=len(ids),missing_previous=len(prev-ids))
 assert prev<=ids;prev=ids
del ids,prev
topics=Counter(t for c,s,t in rows('full'));cfg=read(q/'configs/nested_chains_config.json')
bychain=cfg['p4a_core_chains']+cfg['p4b_extended_chains']
alloc={k:allocate_proportional_largest_remainder(k,topics) for k in cfg['scales']}
count={k:Counter() for k in alloc};seen=set()
for topic,group in itertools.groupby(rows('full'),lambda r:r[2]):
 assert topic not in seen,topic
 seen.add(topic);batch=[(c,s,t,'') for c,s,t in group]
 assert len(batch)==topics[topic]
 chains={'A':[r[0] for r in batch]}
 for meta in bychain:chains[meta['chain_id'][-1].upper()]=[i[0] for i in build_seeded_topic_orders(batch,meta['chain_seed'])[topic]]
 for k in alloc:
  pairs={tag:set(cs[:alloc[k][topic]]) for tag,cs in chains.items()}
  for i,j in itertools.combinations(pairs,2):count[k][i+j]+=len(pairs[i]&pairs[j])
for k in alloc:
 a=[c for c,s,t in rows(str(k//1000)+'k')]
 # Verify that the frozen A manifests use exactly the full-topic prefixes
 actual=set(a);target=set()
 for t,b in itertools.groupby(rows('full'),lambda r:r[2]):target.update(i[0] for i in itertools.islice(b,alloc[k][t]))
 assert actual==target
result.update(overlap_clip_counts=count,topics=len(topics),source='Reconstruction from frozen full metadata, not server manifest attestation')
save('CHAIN_OVERLAP.json',result);print(result)
