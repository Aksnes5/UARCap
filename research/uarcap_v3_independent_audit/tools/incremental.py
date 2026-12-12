"""Usage: incremental.py extracted_root FULL_GIT_SHA PTB_JAR. Read snapshots only."""
import recheck as rr
from recheck import *
import raw_cider, tempfile, datetime, math
methods=dict(zip(['Original','F1','F2A','F2B','F3','F4','F5'],['original','f1_whole_budget','f2a_random_span_seedA','f2b_random_span_seedB','f3_consensus_only','f4_visual_only','f5_qfes_joint']))
def tid(db,k,m):return task(db,k,methods[m])
def load(directory):
 live=directory/'research/uarcap_v3_live_status'
 old_out=rr.out
 try:
  with tempfile.TemporaryDirectory() as tmp:
   rr.out=P(tmp)
   data=inputs(live,directory.parent/'ready')
   results=list(csv.DictReader((rr.out/'RUN_CROSSCHECK.csv').open()))
 finally:rr.out=old_out
 return live,*data,results
if __name__=='__main__':
 directory,commit,jar=P(sys.argv[1]),sys.argv[2],sys.argv[3]
 assert re.fullmatch('[a-f0-9]{40}',commit)
 live,ids,preds,refs,scores,receipts,results=load(directory)
 orig={r['task']:r for r in csv.DictReader((out/'RUN_CROSSCHECK.csv').open())}
 assert set(orig)<=set(preds)
 prior_index=read(directory.parent/'live/research/uarcap_v3_live_status/public_artifacts/index.json')['entries']
 index=read(live/'public_artifacts/index.json')['entries']
 for t,item in prior_index.items():
  for key in ['metrics_xz_sha256','prediction_xz_sha256','receipt_sha256']:
   assert item[key]==index[t][key]
 new=sorted(set(preds)-set(orig))
 tasks=read(live/'TASK_STATUS_FULL.json')['tasks']
 runtime=read(live/'SERVER_RUNTIME_STATUS.json')
 assert {t['task_id'] for t in tasks if t['certified_formal_result']}==set(preds)
 note=(live/'CURRENT_STATUS_ZH.md').read_text(encoding='utf8')
 current=runtime['current_task']
 raw=next(i for i in note.splitlines() if '当前任务' in i)
 stats=(live/'STATISTICAL_RESULTS.csv').read_text(encoding='utf-8-sig')
 checks={p:sha((live/p).read_bytes()) for p in ['CURRENT_STATUS_ZH.md','SERVER_RUNTIME_STATUS.json','ALL_EXPERIMENT_RESULTS.csv','TASK_STATUS_FULL.json','GPU_RUNTIME_LEDGER.json','STATISTICAL_RESULTS.csv','SCIENTIFIC_FINDINGS.md','public_artifacts/index.json','P2_GATE_RESULT.json']}
 snap=dict(branch='bn/uarcap-v3-stage1-preflight-20261206',sha=commit,generated_utc=runtime['generated_utc'],
   beijing=datetime.datetime.fromisoformat(runtime['generated_utc'].replace('Z','+00:00')).astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
   snapshot_only=True,source_sha256=checks,task_count=len(tasks),states=Counter(t['state'] for t in tasks),
   failed=[t['task_id'] for t in tasks if t['state']=='FAILED'],formal_evaluations=len(preds),
   added_since_128c4ed=new,unchanged_verified=len(prior_index),p2_complete=sum(t.startswith('p2__') for t in preds),
   p2_total=sum(t['phase']=='P2' and t['task_type']=='eval_2990' for t in tasks),
   worker_pid=runtime['v3_worker_pid'],task=current,progress=raw,util_pct=runtime['gpu_util_pct'],
   gpu_hours=read(live/'GPU_RUNTIME_LEDGER.json')['actual_completed_gpu_hours'],
   estimated_remaining_hours=float(re.search('基准.*?([0-9.]+) h',note)[1]),
   pending_evaluation=next(s for s in note.splitlines() if '待验证/待评估' in s),
   published_conf_ids=sorted(set(re.findall('CONF_[1-8]',stats))),
   stale_blocked='blocked QFES runs' in (live/'SCIENTIFIC_FINDINGS.md').read_text(encoding='utf8'))
 print(snap['states'],current,new)
 save('LATEST_SERVER_SNAPSHOT.json',snap)
 csvout('LATEST_RUN_CROSSCHECK.csv',results)
 # Recompute only the new predictions. All prior metrics, predictions and receipts are identical Git inputs.
 cached=[]
 if len(sys.argv)>4:
  older=P(sys.argv[4])/'research/uarcap_v3_live_status/public_artifacts/index.json'
  assert sha(older.read_bytes())==read(out/'SNAPSHOT_a928fb1.json')['source_sha256']['public_artifacts/index.json']
  verified=read(older)['entries']
  assert verified.keys()<=index.keys()
  for task_id,e in verified.items():
   assert all(index[task_id][k]==e[k] for k in ['metrics_xz_sha256','prediction_xz_sha256','receipt_sha256'])
  cached=[r for r in csv.DictReader((out/'INCREMENTAL_CIDER_CHECK.csv').open()) if r['task'] in verified]
  assert {(r['split'],r['task']) for r in cached}=={(s,t) for s in ids for t in verified if t not in orig}
  snap['unchanged_since_a928fb1']=len(verified)
  snap['new_since_a928fb1']=sorted(index.keys()-verified.keys())
  save('LATEST_SERVER_SNAPSHOT.json',snap)
  new=snap['new_since_a928fb1']
 delta={t:preds[t] for t in new}
 tokens=raw_cider.tokenize([v for p in delta.values() for v in p.values()]+[v for group in refs.values() for v in group],jar)
 raw_rows=[]
 for sn,q in ids.items():
  recalc=raw_cider.compute(q,refs,delta,tokens)
  for t,x in recalc.items():
   err=np.abs(scores[sn][t]-x)
   assert max(err)<1e-7
   raw_rows.append(dict(split=sn,task=t,n=len(x),from_captions=np.mean(x),max_abs_error=max(err)))
 csvout('INCREMENTAL_CIDER_CHECK.csv',cached+raw_rows)
 table=[]; configs={}
 for db in [F,M]:
  for k in [5,7]:
   for label in methods:
    t=tid(db,k,label);rec=receipts.get(t)
    status=next(v['state'] for v in tasks if v['task_id']==t)
    item=dict(database=db,k=k,method=label,task_id=t,state=status)
    item.update({sn:round(float(values[t].mean()),4) if rec else '' for sn,values in scores.items()})
    item.update(prediction_sha256=rec['prediction_sha256'] if rec else '',evidence_sha256=rec['ext_sha256'] if rec else '')
    if rec:
     assert rec['k']==k and rec['task_id']==t
     configs[t]={u:rec[u] for u in ('checkpoint_sha256','inference_config_id','input_text_fingerprint','ext_sha256','generated_utc','k','shard_resume_enabled')}
     configs[t].update({u:rec['load_audit'].get(u) for u in ('model_eval_called','prompt_sha256','n_missing_keys')})
    table.append(item)
 csvout('QFES_K5_K7_RESULTS.csv',table)
 save('QFES_RECEIPT_CHECK.json',configs)
 print('paired table',len(table),'error',max(r['max_abs_error'] for r in raw_rows))
