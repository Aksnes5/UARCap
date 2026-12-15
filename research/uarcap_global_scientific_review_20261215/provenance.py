from audit_cpu import *
import subprocess,urllib.parse
g=lambda *a:subprocess.check_output(['git','--no-lazy-fetch',*a]).decode('utf8').strip()
heads={line.split('refs/heads/')[1]:line.split()[0] for line in (d/'heads15.txt').read_text('utf-8-sig').splitlines()}
ranges={
 'run_v2_overnight_worker.py':['169-223','226-292','298-355','360-371','375-411','417-440','446-502'],
 'gen_utility.py':['56-65','81-132','158-199','214-227','306-352','356-383'],
 'temporal_retrieval.py':['59-106','128-232','340-374','409-436'],
 'official_eval.py':['88-185'],'reserve_expansion.py':['45-114'],'evcap_runtime.py':['113-138','151-174'],
 'semantic_lcev.py':['62-116'],'expanded_mrrb.py':['64-94','97-131','142-163'],
 'vgkd_distill.py':['65-101','104-139','293-356','386-418'],'attribution_invariance.py':['39-45','57-124','165-166'],
 'trainer.py':['263-297','303-362','364-388','454-548'],'evcap_bridge.py':['244-259','479-565','641-708'],
 'utility_learner.py':['52-149','399-457'],'decision_calibrator.py':['78-95','142-248'],'candidates.py':['85-145','147-230'],
 'runner.py':['118-191'],'verifier_model.py':['44-102','341-378','396-415'],'role_pairs.py':['73-104','139-238'],
 'run_next_method_gpu_stage.py':['279-320','348-386','493-515','569-595'],'event_window.py':['47-125','143-197'],
 'four_cell_supervision.py':['71-116','137-153','204-236'],'stats_eval.py':['28-89','252-320'],
 'asset_builders.py':['37-50','239-262'],'token_budget.py':['36-44','166-173'],'dispute_extractor.py':['210-237']}
spec=j(r/'SNAPSHOTS.json')
out={'repository':'https://github.com/Aksnes5/UARCap','date_Asia_Shanghai':'2026-12-15','heads_at_fetch':heads,'sources':{},'metadata':{'training_archive':'https://huggingface.co/datasets/AlexZigma/msr-vtt/resolve/main/data/MSR-VTT.ZIP','entry':'MSR-VTT/train_val_annotation/train_val_videodatainfo.json','train_sha256':sha((d/'trainval15.json').read_bytes()),'test_zip':'https://huggingface.co/datasets/AlexZigma/msr-vtt/resolve/main/data/test_videodatainfo.json.zip','test_zip_sha256':sha((d/'public14.zip').read_bytes())}}
for root,(rev,pattern) in spec.items():
 commit=g('rev-parse',rev);branches=[k for k,v0 in heads.items() if v0==commit]
 if not branches:
  branches=[x.strip().removeprefix('origin/') for x in g('branch','-r','--contains',commit).splitlines() if x.strip().removeprefix('origin/') in heads]
 tree={p.split('\t',1)[1]:p.split()[2] for p in g('ls-tree','-r',rev).splitlines()}
 files=[]
 for f in sorted((d/root).rglob('*')):
  if not f.is_file():continue
  p=f.relative_to(d/root).as_posix()
  if not re.search(pattern,p):continue
  raw=f.read_bytes();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==tree[p],p
  if p.endswith('.json'):json.loads(raw)
  url=out['repository']+'/blob/'+commit+'/'+urllib.parse.quote(p)
  row=dict(path=p,sha256=sha(raw),url=url)
  if root in ('v2','fix1') and f.name in ranges:row['code_lines']=ranges[f.name]
  files.append(row)
 assert files,root
 out['sources'][root]=dict(commit=commit,head_or_containing_branches=branches,files=files)
print(len(heads),len(spec),sum(len(a['files']) for a in out['sources'].values()))
print([(k,x['head_or_containing_branches'][:2]) for k,x in out['sources'].items() if x['commit'] not in heads.values()])
save('SOURCE_PROVENANCE.json',out)
