from replay import *
import subprocess
files={}
for x in csv.DictReader((out/'ALL_RESEARCH_ASSET_INDEX.csv').open(encoding='utf-8-sig')):
 f=x['path'];b=x['blob_sha']
 if x['inspection']=='tree only' and (re.search(r'\.(py|md|txt|tex|csv|yaml|bib|sh)$|SHA256SUMS|/metrics.json|/external_test_(full|100k)_top20.json|external/external_test_top20.json|/top20_full_exact_raw.json|/eval_msvd_.*captions.json',f,re.I) or (f.endswith('.json') and re.search('manifest|summary|receipt|audit|protocol|formal_20261204|route_f|report|analysis|config',f,re.I))):
  files[b]=f
 if x['inspection']=='tree only' and (f.endswith(('.zip','.gz','.sha256')) or f.startswith('research/') and f.endswith(('.json','.jsonl','.tsv'))):
  files[b]=f
keys=sorted(files,key=lambda b:(not bool(re.search('route_f|direction_d|external_test_top20|top20_full_exact|pkg2|msvd|evcap_fix_video',files[b])),files[b]))
for i in range(0,len(keys),210):
 print(i,len(keys),flush=True)
 subprocess.run(['git','-c','fetch.negotiationAlgorithm=noop','fetch','-q','--no-write-fetch-head','--no-tags','--no-recurse-submodules','--filter=blob:none','origin',*keys[i:i+210]],check=True)
