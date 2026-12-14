from pathlib import Path as P
import sys, json, csv, hashlib, re
import numpy as np
out=P(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'uarcap_v3_independent_audit/tools'))
from incremental import load,raw_cider
d=out.parents[2]/'auditdata'
def save(f,v):
 (out/f).write_bytes((json.dumps(v,ensure_ascii=False,indent=2,default=lambda a:a.item())+'\n').encode())
def table(f,v):
 with (out/f).open('w',encoding='utf8',newline='') as h:
  w=csv.DictWriter(h,list(v[0]),lineterminator='\n');w.writeheader();w.writerows(v)
if __name__=='__main__':
 l,ids,preds,refs,scores,rec,results=load(d/'live14')
 assert len(results)==108 and all(x['ordered']=='True' and x['different_refs']=='0' and x['shard']=='False' for x in results)
 table('VERIFIED_RUNS.csv',results)
 jar=d/'ptb/pycocoevalcap/tokenizer/stanford-corenlp-3.4.1.jar'
 assert hashlib.sha256(jar.read_bytes()).hexdigest()=='2fcb91bb7a111f93d71e264f4ee0e3afd19ba0dde6d21b38605088df9e940399'
 toks=raw_cider.tokenize([s for h in preds.values() for s in h.values()]+[s for a in refs.values() for s in a],str(jar))
 rows=[]
 for sn,q in ids.items():
  for t,v in raw_cider.compute(q,refs,preds,toks).items():
   e=max(abs(v-scores[sn][t]));assert e<1e-7
   rows.append(dict(split=sn,n=len(q),task=t,mean=np.mean(v),max_error=e))
  print(sn,len(rows),max(z['max_error'] for z in rows),flush=True)
 table('CAPTION_REPLAY.csv',rows)
