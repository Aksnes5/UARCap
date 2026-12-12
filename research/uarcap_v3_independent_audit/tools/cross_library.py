"""Exploratory paired contrast, identical queries, limited to common controls at fe59091."""
from incremental import *
snap=read(out/'LATEST_SERVER_SNAPSHOT.json')
a=P(sys.argv[1])/'research/uarcap_v3_live_status/public_artifacts'
assert sha((a/'index.json').read_bytes())==snap['source_sha256']['public_artifacts/index.json']
entries=read(a/'index.json')['entries']
def load_scores(t):
    e=entries[t];b=(a/e['metrics_xz']).read_bytes()
    assert sha(b)==e['metrics_xz_sha256']
    d=json.loads(lzma.decompress(b))
    assert d['prediction_sha256']==e['source_prediction_sha256']
    return {s:z['per_sample_cider'] for s,z in d['splits'].items()}
data={(db,m):load_scores(tid(db,7,m)) for db in [F,M] for m in ['Original','F1','F2A','F2B']}
items=[]
for s,n in [('test2690',2690),('dev300',300),('test2990',2990)]:
    q=sorted(data[F,'Original'][s])
    assert len(q)==n and all(sorted(v[s])==q for v in data.values())
    def effect(db,arm):
        def arr(m):return 100*np.array([data[db,m][s][i] for i in q])
        return (arr('F1') if arm=='F1' else (arr('F2A')+arr('F2B'))/2)-arr('Original')
    for arm in ('F1','F2_mean'):
        u=effect(F,arm);v=effect(M,arm)
        for B in (2000,10000):
            rr.DRAWS=B
            items.append(dict(split=s,arm=arm,draws=B,FULL=float(u.mean()),MSR=float(v.mean()),**boot(u-v)))
for B in (2000,10000):
    group=sorted([e for e in items if e['draws']==B],key=lambda x:x['p_plus'])
    running=0.
    for i,e in enumerate(group):
        running=max(running,min(1,e['p_plus']*(len(group)-i)))
        e['holm6_sensitivity']=running
save('CROSS_LIBRARY_K7.json',dict(sha=snap['sha'],label='post hoc, NOT CONF',k=7,contrast='(FULL arm - FULL Original) - (MSR arm - MSR Original)',units='CIDEr x100, paired video, no source clusters',seed=42,correction='six overlapping exploratory contrasts (2 controls x 3 splits), separately per draw count. Does not cover all post hoc analyses.',rows=items))
print(items[:4])
