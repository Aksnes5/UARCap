#!/usr/bin/env bash
set -euo pipefail
RT=/home/bn/uarcap_v3_runtime
export LD_LIBRARY_PATH="$RT/nvidia_580_178_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
WT=/home/bn/uarcap_v3_stage1_wt
DEST="$WT/research/uarcap_v3_stage1_preflight"
BR=bn/uarcap-v3-stage1-preflight-20261206
[ -e "$WT/.git" ] || exit 0
mkdir -p "$DEST"
for f in PREFLIGHT_RECEIPT.json SERVER_ASSET_AUDIT.json BASELINE_REPLAY_AUDIT.json GPU_CAPACITY_REAL_ESTIMATE.json SERVER_PREFLIGHT_SUMMARY.md STATISTICAL_ANALYSIS_PENDING_CORRECTION.json TIMER_STATUS.json NEW_PREDICTION_REUSE_AUDIT.json MSVD_ASSET_VERIFICATION.json; do
  [ -f "$RT/preflight/$f" ] && cp "$RT/preflight/$f" "$DEST/"
done
[ -f /home/bn/uarcap_v3_runtime/server_paths.path_adaptation.diff ] && cp /home/bn/uarcap_v3_runtime/server_paths.path_adaptation.diff "$DEST/"
python3 - "$RT" "$DEST" <<'PY'
import json,subprocess,datetime,os,sys
rt,dest=sys.argv[1:3]
def out(cmd):
    try: return subprocess.check_output(cmd,text=True).strip()
    except Exception: return ''
gpu=out(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'])
wpid=0
try: wpid=int(open(f'{rt}/worker.pid').read().strip())
except Exception: pass
alive=False
if wpid:
    try: alive=os.path.exists(f'/proc/{wpid}')
    except Exception: pass
st={'schema':'uarcap_v3.server_runtime_status.v1','generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'gpu':gpu,'gpu_lock_file':'/home/bn/videoufo_research/gpu.lock',
 'v3_worker_pid':wpid,'v3_worker_alive':alive,
 'legacy_eval_running':bool(out(['pgrep','-f','^/home/bn/anaconda3/envs/videollama2/bin/python -u eval_textonly_original.py'])),
 'disk':out(['df','-h','/home/bn']).splitlines()[-1] if out(['df','-h','/home/bn']) else '',
 'pinned_commit':'29ec97deb49b3c355c80f11ad2577b68957b7358',
 'preflight_repo_root':'/home/bn/UARCap_v3_repo',
 'notes':'Worker launched by auto_takeover only after legacy queue completion and GPU idle verification; stage0 DAG task is the single GPU preflight.'}
json.dump(st,open(f'{dest}/SERVER_RUNTIME_STATUS.json','w'),indent=2)
timers=out(['systemctl','--user','list-timers','--all','--no-pager'])
json.dump({'schema':'uarcap_v3.timer_status.v1','generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'active':out(['systemctl','--user','is-active','uarcap-v3-stage1-gpu-preflight.timer']),
 'list_timers':timers},open(f'{dest}/TIMER_STATUS.json','w'),indent=2)
PY
cd "$WT"
git add research/uarcap_v3_stage1_preflight
if git diff --cached --quiet; then exit 0; fi
python3 - "$DEST" <<'PY'
import hashlib,json,pathlib,sys,datetime
root=pathlib.Path(sys.argv[1])
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<20),b''): h.update(c)
    return h.hexdigest()
files=[]
for p in sorted(root.rglob('*')):
    if p.is_file() and p.name not in ('MANIFEST.json','SHA256SUMS.txt'):
        files.append({'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':sha(p)})
man={'schema':'uarcap_v3.stage1_preflight_bundle.v1','generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pinned_commit':'29ec97deb49b3c355c80f11ad2577b68957b7358','n_files':len(files),'files':files}
(root/'MANIFEST.json').write_text(json.dumps(man,indent=2)+'\n')
(root/'SHA256SUMS.txt').write_text(''.join(f"{f['sha256']}  {f['path']}\n" for f in files))
PY
git add research/uarcap_v3_stage1_preflight/MANIFEST.json research/uarcap_v3_stage1_preflight/SHA256SUMS.txt
git commit -q -m "stage(v3-preflight): update receipts, runtime/timer status, capacity and checksums

Co-Authored-By: Claude Code <noreply@anthropic.com>" || exit 0
git push origin HEAD:refs/heads/$BR >> "$RT/logs/stage_deliver.log" 2>&1 || true
