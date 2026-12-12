"""Read-only compare frozen DAG with published task metadata."""
from recheck import *
frozen, live = map(P,sys.argv[1:3])
def byid(p):
    rows=read(p)['tasks']
    m={r['task_id']:r for r in rows}
    assert len(rows)==len(m)
    return m
a=byid(frozen/'research/uarcap_query_guided_selection/TASK_DAG.json')
b=byid(live/'TASK_STATUS_FULL.json')
for row in b.values():
    row['depends_on'] = list(filter(None,row['depends_on'].split(';')))
assert a.keys()==b.keys() and len(a)==249
assert set(read(live/'public_artifacts/index.json')['entries'])=={k for k,r in b.items() if r['certified_formal_result']}
def dep(m,k,prev=()):
    assert k not in prev
    return set(m[k]['depends_on']).union(*(dep(m,h,prev+(k,)) for h in m[k]['depends_on']))
phases={p:Counter(r['state'] for r in b.values() if r['phase']==p) for p in sorted({r['phase'] for r in b.values()})}
r=dict(phase_counts=phases,changed_deps=[k for k in a if set(a[k]['depends_on'])!=set(b[k]['depends_on'])],
       changed_estimates={k:[a[k]['est_gpu_hours'],b[k]['est_gpu_hours']] for k in a if a[k]['est_gpu_hours']!=b[k]['est_gpu_hours']},
       live_zero_eval=[k for k in b if b[k]['task_type']=='eval_2990' and not b[k]['est_gpu_hours']],
       live_a3={k:sorted(dep(b,k)) for k in b if 'a3_joint_qfes_adaptive' in k},
       states=Counter(t['state'] for t in b.values()),derived=Counter(t['derived_state'] for t in b.values()))
print({k:len(v) for k,v in r.items()})
save('DAG_CROSSCHECK.json',r)
