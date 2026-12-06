#!/usr/bin/env bash
set -euo pipefail
RT=/home/bn/uarcap_v3_runtime
REC="$RT/preflight/PREFLIGHT_RECEIPT.json"
OUT="$RT/preflight/BASELINE_REPLAY_AUDIT.json"
HIST="$RT/../uarcap_original_baseline_results_wt/research/original_paper_faithful_baseline/results/textonly_probe/generated_captions.json"
for i in $(seq 1 240); do
  if [ -f "$REC" ] && python3 -c "import json;d=json.load(open('$REC'));import sys;sys.exit(0 if d.get('per_check_status',{}).get('SP01_TEXTONLY_CKPT_AND_EVALMODE',{}).get('status')=='PASS' else 1)" 2>/dev/null; then break; fi
  pgrep -f 'uarcap_qfes.server_runner' >/dev/null || break
  sleep 30
done
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python - "$RT" "$REC" "$HIST" "$OUT" <<'PY'
import json,sys,os,datetime,hashlib
rt,recp,histp,outp=sys.argv[1:5]
rec=json.load(open(recp)) if os.path.exists(recp) else {}
probe=os.path.join(rt,'preflight','sp01_sp02_probes','faithful_30','generated_captions.json')
result={'schema':'uarcap_v3.baseline_replay_audit.v2','generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'sp01_status':rec.get('per_check_status',{}).get('SP01_TEXTONLY_CKPT_AND_EVALMODE',{}).get('status'),
 'sp02_status':rec.get('per_check_status',{}).get('SP02_SHARD_INVARIANCE_GATE',{}).get('status'),
 'sp06_status':rec.get('per_check_status',{}).get('SP06_K0_PROMPT_INTERFACE_AST_AND_SMOKE_CHECK',{}).get('status'),
 'core_launch_gate_pass':rec.get('core_launch_gate_pass'),
 'shard_resume_authorized':rec.get('shard_resume_authorized')}
if os.path.exists(probe) and os.path.exists(histp):
    rows=json.load(open(probe)); hist={r['image_name']:r['prediction'].strip() for r in json.load(open(histp))}
    matched=0; diffs=[]
    for r in rows:
        k=r['image_name']; p=r['prediction'].strip()
        if k in hist and hist[k]==p: matched+=1
        else: diffs.append({'image_name':k,'current':p,'historical':hist.get(k)})
    n=len(rows)
    result.update({'n_probe':n,'n_exact_match':matched,'exact_match_rate':round(matched/max(1,n),6),
      'historical_source':histp,'diff_sample':diffs[:5],
      'comparability':'COMPARABLE_ORIGINAL_LOOP' if matched==n else 'DIFFERENCES_PRESENT_DO_NOT_MIX_WITHOUT_REVIEW'})
else:
    result.update({'n_probe':0,'n_exact_match':0,'comparability':'NOT_AVAILABLE'})
json.dump(result,open(outp,'w'),indent=2)
print(json.dumps(result,indent=2))
PY
