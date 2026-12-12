"""Exploratory P5 comparisons only. No expansion of the frozen confirmatory tests."""
from recheck import *
import recheck
d=P(sys.argv[1])
ids,preds,ref,scores,rec=inputs(d/'live/research/uarcap_v3_live_status',d/'ready')
recheck.DRAWS=10000
rows=[]
for db in (F,M,'videoufo_100k'):
  prefix='p5__'+db+'__'
  chosen=max([task(db,k) for k in (1,3,5,7)],key=lambda u:scores['dev300'][u].mean())
  fixed=prefix+'fixed_mean_token_matched_ctrl'
  for tid in sorted(t for t in preds if t.startswith(prefix) and t!=fixed):
    for control in [fixed,chosen]:
      v=boot(scores['test2690'][tid]-scores['test2690'][control])
      rows.append(dict(treatment=tid,control=control,split='test2690',**v))
peak=0.
for i,r in enumerate(sorted(rows,key=lambda t:t['p_plus'])):
  peak=max(peak,min(1,r['p_plus']*(len(rows)-i)))
  r['holm_exploratory_18']=round(peak,6)
csvout('P5_EXPLORATORY.csv',rows)
print([(i['treatment'],i['control'],i['delta'],i['holm_exploratory_18']) for i in rows if i['holm_exploratory_18']<.05])
