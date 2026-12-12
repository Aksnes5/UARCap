"""Incremental verification relative to the audited fe59091. Require git blobs and the original PTB jar."""
import sys,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'tools'))
from incremental import load,raw_cider
from recheck import read,sha,csvout,save
import numpy as np

def checked(directory,commit):
    subject='research/uarcap_v3_live_status'
    base=directory/subject
    assert len(commit)==40 and all(k in '0123456789abcdef' for k in commit)
    obj=subprocess.check_output(['git','-C',str(here),'ls-tree','-r','--full-tree',commit,subject]).decode()
    tree={l.split('\t',1)[1]:l.split()[2] for l in obj.splitlines()}
    paths=['public_artifacts/index.json','SERVER_RUNTIME_STATUS.json','ALL_EXPERIMENT_RESULTS.csv',
           'TASK_STATUS_FULL.json','GPU_RUNTIME_LEDGER.json','CURRENT_STATUS_ZH.md','STATISTICAL_RESULTS.csv']
    import hashlib
    for n in paths:
        b=(base/n).read_bytes()
        assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==tree[subject+'/'+n]
    return {n:sha((base/n).read_bytes()) for n in paths}

def main():
    directory,commit,jar=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
    assert sha(Path(jar).read_bytes())=='2fcb91bb7a111f93d71e264f4ee0e3afd19ba0dde6d21b38605088df9e940399'
    hashes=checked(directory,commit)
    baseline=read(here.parent/'LATEST_SERVER_SNAPSHOT.json')
    prior=directory.parent/'extra/research/uarcap_v3_live_status/public_artifacts/index.json'
    assert sha(prior.read_bytes())==baseline['source_sha256']['public_artifacts/index.json']
    old=read(prior)['entries']
    base,ids,preds,refs,scores,receipts,checks=load(directory)
    ix=read(base/'public_artifacts/index.json')['entries']
    for t,e in old.items():
        for key in ['prediction_xz_sha256','metrics_xz_sha256','receipt_sha256']:assert ix[t][key]==e[key]
    assert all(r['ordered']=='True' and r['different_refs']=='0' and r['shard']=='False' for r in checks)
    status=read(base/'TASK_STATUS_FULL.json')['tasks']
    assert {t['task_id'] for t in status if t['certified_formal_result']}==set(preds)
    additions={t:preds[t] for t in sorted(set(preds)-set(old))}
    toks=raw_cider.tokenize([x for z in additions.values() for x in z.values()]+[x for z in refs.values() for x in z],jar)
    rows=[]
    for sn,q in ids.items():
        for t,v in raw_cider.compute(q,refs,additions,toks).items():
            err=float(np.max(np.abs(v-scores[sn][t])))
            assert err<1e-7
            rows.append(dict(split=sn,task=t,n=len(q),mean=float(np.mean(v)),max_err=err,sha256=receipts[t]['prediction_sha256']))
    r=read(base/'SERVER_RUNTIME_STATUS.json')
    info=dict(commit=commit,generated_utc=r['generated_utc'],previous=baseline['sha'],unchanged=len(old),added=list(additions),
              formal=len(preds),p2=sum(t.startswith('p2__') for t in preds),verified_tasks=sum(z['state']=='COMPLETE_VERIFIED' for z in status),
              hours=read(base/'GPU_RUNTIME_LEDGER.json')['actual_completed_gpu_hours'],inputs=hashes,checks=rows)
    save(here/('snapshot_'+commit[:7]+'.json'),info)
    csvout(here/('runs_'+commit[:7]+'.csv'),checks)
    print(info['added'],info['formal'],info['p2'],info['hours'],max(x['max_err'] for x in rows))
if __name__=='__main__':main()
