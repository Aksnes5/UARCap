"""Disjoint attribution of the *observed* CIDEr contrast. No causal mediation claim."""
from verify_new import here,read,save,sys,Path,np
from incremental import F,M,tid
from recheck import sha
import json,lzma
root=Path(sys.argv[1])
a=root/'later/research/uarcap_v3_live_status/public_artifacts'
assert sha((a/'index.json').read_bytes())==read(here/'snapshot_170dfcc.json')['inputs']['public_artifacts/index.json']
ix=read(a/'index.json')['entries']
q=(root/'ready/manifests/msrvtt_untouched2690.tsv').read_text().splitlines()
assert len(q)==2690 and q==sorted(set(q))
def pull(db,m,k=7):
    e=ix[tid(db,k,m)]
    def get(key):
        x=(a/e[key]).read_bytes()
        assert sha(x)==e[key+'_sha256']
        return json.loads(lzma.decompress(x))
    pred={i['image_name']:i['prediction'] for i in get('prediction_xz')}
    scores=get('metrics_xz')['splits']['test2690']['per_sample_cider']
    assert sorted(scores)==q
    return np.array([pred[i] for i in q]),np.array([scores[i]*100 for i in q])
def describe(x,mask):
    return dict(n=int(mask.sum()),mass=float(x[mask].sum()/len(q)),wins=int((x[mask]>1e-10).sum()),losses=int((x[mask]<-1e-10).sum()))
data={}
for db in (F,M):
    o,b=pull(db,'Original')
    o5,_=pull(db,'Original',5)
    f4,_=pull(db,'F4')
    f5,s=pull(db,'F5')
    f2a,_=pull(db,'F2A')
    f2b,_=pull(db,'F2B')
    diff=s-b
    events={'return5':o5==f5,'also_F4':f4==f5,
            'shorter':np.array([len(y.split())<len(x.split()) for x,y in zip(o,f5)])}
    rows=[]
    for i in range(8):
        state={tag:bool(i&(1<<j)) for j,tag in enumerate(events)}
        mask=f5!=o
        for tag,flag in state.items():mask&=(events[tag]==flag)
        rows.append(dict(**state,**describe(diff,mask)))
    assert sum(t['n'] for t in rows)==int(sum(o!=f5))
    assert abs(sum(t['mass'] for t in rows)-diff.mean())<1e-9
    both=(f2a==f5)&(f2b==f5)&(o!=f5)
    data[db]=dict(disjoint_changed_only=rows,also_matches_both_random=describe(diff,both),
                  return_and_shorter=describe(diff,(o!=f5)&events['return5']&events['shorter']),
                  return_and_F4=describe(diff,(o!=f5)&events['return5']&events['also_F4']))
    print(db,data[db])
save(here/'OVERLAP.json',dict(n=len(q),split='test2690',k=7,unit='CIDEr x100 sum of differences divided by 2690',data=data))
