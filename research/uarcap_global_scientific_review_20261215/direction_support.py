"""Training-only lexical feasibility screen. No model, no generated labels."""
from audit_cpu import *
z=j(v1/'stage0/SOURCE_SPLIT_MANIFEST.json')
c=z['video_to_cluster']
train=z['splits_videos']['train_512']+z['splits_videos']['reserve_train_pool']
assert len(set(train))==5539
refs=collections.defaultdict(list)
for a in j(d/'trainval15.json')['sentences']:
 refs[a['video_id']].append(a['caption'].lower())
pairs=[
 ('open','open(?:s|ing|ed)?','clos(?:e|es|ing|ed)'),
 ('enter','enter(?:s|ing|ed)?','exit(?:s|ing|ed)?|leav(?:e|es|ing)'),
 ('ascend','go(?:es|ing)? up|climb(?:s|ing)? up|ascend(?:s|ing)?','go(?:es|ing)? down|climb(?:s|ing)? down|descend(?:s|ing)?'),
 ('rise','stand(?:s|ing)? up','sit(?:s|ting)? down'),
 ('lift','pick(?:s|ing)? up|lift(?:s|ing)?','put(?:s|ting)? down|lower(?:s|ing)?'),
 ('push','push(?:es|ing)?','pull(?:s|ing)?'),
 ('put_on','put(?:s|ting)? on','tak(?:e|es|ing) off'),
 ('attach','attach(?:es|ing)?|connect(?:s|ing)?','detach(?:es|ing)?|disconnect(?:s|ing)?'),
 ('throw','throw(?:s|ing)?','catch(?:es|ing)?'),
 ('fill','fill(?:s|ing)?','empt(?:y|ies|ying)')]
rows=[];all_s=set()
for k,a,b in pairs:
 x,y=set(),set()
 aa,bb=[re.compile(r'\b(?:'+t+r')\b') for t in [a,b]]
 for v in train:
  i,jj=[sum(bool(t.search(s)) for s in refs[v]) for t in [aa,bb]]
  if i>=2 and jj==0:x.add(c[v])
  if jj>=2 and i==0:y.add(c[v])
 all_s.update(x|y)
 rows.append(dict(family=k,left_sources=len(x),right_sources=len(y),max_disjoint_pairs_before_matching=min(len(x),len(y))))
table('DIRECTION_SUPPORT.csv',rows)
print(rows,len(all_s),sum(a['max_disjoint_pairs_before_matching'] for a in rows))
