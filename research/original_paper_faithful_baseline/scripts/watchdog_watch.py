#!/usr/bin/env python3
import json,os,subprocess,time,datetime
from pathlib import Path
RT=Path('/home/bn/uarcap_original_baseline_runtime')
LOG=RT/'watchdog/patrol_log.jsonl'; STATE=RT/'watchdog/state.json'
def running(pat):
    return subprocess.run(['pgrep','-f',pat],capture_output=True,text=True).returncode==0
def gpu():
    try:
        o=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True).strip()
        return o
    except Exception: return 'n/a'
def size(p):
    try: return os.path.getsize(p)
    except Exception: return 0
def mtime(p):
    try: return os.path.getmtime(p)
    except Exception: return 0
st=json.load(open(STATE)) if STATE.exists() else {'restarts':0}
base=RT/'baseline_msrvtt_k7_prompt5'; tier=RT/'videoufo_full_k7'
info={
 'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'baseline_eval_running':running('baseline_msrvtt_k7_prompt5'),
 'tier_rerank_running':running('build_tier_rerank.py'),
 'queue_driver_running':running('queue_full_tier.sh'),
 'full_tier_eval_running':running('videoufo_full_k7'),
 'gpu':gpu(),
 'baseline_generated_count': size(next(iter(base.glob('*generated_captions.json')),'')) if list(base.glob('*generated_captions.json')) else 0,
 'tier_rerank_bytes':size(RT/'assets/external_test_videoufo_full_rerank.json'),
 'full_tier_generated_count': size(next(iter(tier.glob('*generated_captions.json')),'')) if list(tier.glob('*generated_captions.json')) else 0,
 'log_mtimes':{p.name:mtime(p) for p in (RT/'logs').glob('*.log')},
 'restarts':st['restarts'],
}
# bounded recovery: if nothing is running and neither result finalized, restart queue driver
idle=not any([info['baseline_eval_running'],info['tier_rerank_running'],info['queue_driver_running'],info['full_tier_eval_running']])
done_base=bool(list(base.glob('*generated_captions.json')) and size(next(iter(base.glob('*generated_captions.json'))))>1000)
if idle and not done_base and st['restarts']<3:
    subprocess.Popen(['/usr/bin/nohup','/home/bn/uarcap_original_baseline_runtime/harness/queue_full_tier.sh'],
                     stdout=open(RT/'logs/queue_full_tier_driver.log','a'),stderr=subprocess.STDOUT)
    st['restarts']+=1; info['action']='RESTART_QUEUE_DRIVER'; info['restarts']=st['restarts']
else:
    info['action']='NOOP'
json.dump(st,open(STATE,'w'),indent=2)
with open(LOG,'a') as f: f.write(json.dumps(info)+'\n')
print(json.dumps({k:info[k] for k in ('utc','baseline_eval_running','tier_rerank_running','full_tier_eval_running','gpu','action')}))
