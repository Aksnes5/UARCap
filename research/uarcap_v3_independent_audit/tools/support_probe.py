"""CPU control on observed Top-20; rule parse. No model, no formal budget claims."""
from recheck import *
d=P(sys.argv[1])
sys.path.insert(0,str((d.parent/'ready/research/uarcap_query_guided_selection/src').resolve()))
from uarcap_qfes import qfes_filter as q
cases=read(d/'research/uarcap_v3_live_status/retrieval_case_analysis/ALL_CASES.json')['cases']
counts=Counter()
for case in cases:
 block=case['retrieval']['videoufo']
 raw=block['raw_top20']
 pool=[x['caption'] for x in raw];clip=[x['clip_ids'] for x in raw]
 counts['cases']+=1
 counts['duplicate_text_in_pool']+=len(set(pool))!=20
 def run(k):
  rec=q.apply_qfes_method_to_query(case['case_id'],pool,block['top_k']['k'+str(k)],'f3_consensus_only',.2,.65,2026120611,2026120629,q.decompose_caption_rule_based,pool_clip_ids=clip)
  return {(v['caption_index'],s):t for v in rec['traces'] for s,t in v['span_scores'].items()}
 a,b=run(5),run(7)
 counts['same_candidates_in_prefix']+=set(a)=={k for k in b if k[0]<5}
 counts['k5_removable']+=len(a);counts['k7_removable']+=len(b)
 counts['same_raw']+=sum(v['support_raw']==b[k]['support_raw'] for k,v in a.items())
 counts['different_z']+=sum(abs(v['support_z']-b[k]['support_z'])>1e-8 for k,v in a.items())
 counts['k5_constant_or_empty']+=len({v['support_raw'] for v in a.values()})<=1
 counts['k7_constant_or_empty']+=len({v['support_raw'] for v in b.values()})<=1
print(counts)
save('SUPPORT_PROBE_40.json',dict(mode='selected cases, actual Top20, rule parse, no X-CLIP or Vicuna',counts=counts))
