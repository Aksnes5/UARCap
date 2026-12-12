"""Connect the two audited snapshots. Report the newly available k5 whole-caption control."""
from verify_new import here,checked,read,save,Path,sys,np
from paired_followup import boot,holm
from incremental import tid,F,M
from recheck import sha
import lzma,json
def main(root):
    snapshots=[read(here/('snapshot_'+k+'.json')) for k in ['170dfcc','3e07336']]
    indices=[]
    for path,snap in zip(['later','last23'],snapshots):
        assert checked(root/path,snap['commit'])==snap['inputs']
        a=root/path/'research/uarcap_v3_live_status/public_artifacts'
        indices.append(read(a/'index.json')['entries'])
    old,new=indices
    assert set(new)-set(old)=={tid(M,5,'F1')}
    for task,e in old.items():
        for k in ['metrics_xz_sha256','prediction_xz_sha256','receipt_sha256']:
            assert e[k]==new[task][k]
    ids=(root/'ready/manifests/msrvtt_untouched2690.tsv').read_text().splitlines()
    assert len(ids)==2690 and sorted(set(ids))==ids
    def score(db,k,arm):
        entry=new[tid(db,k,arm)]
        b=(a/entry['metrics_xz']).read_bytes()
        assert sha(b)==entry['metrics_xz_sha256']
        v=json.loads(lzma.decompress(b))['splits']['test2690']['per_sample_cider']
        assert sorted(v)==ids
        return np.array([100*v[i] for i in ids])
    effect={(db,k):score(db,k,'F1')-score(db,k,'Original') for db in [F,M] for k in (5,7)}
    interaction={db:effect[db,7]-effect[db,5] for db in [F,M]}
    tests={'MSR5_F1_minus_Original':effect[M,5],'MSR_F1_effect7_minus_effect5':interaction[M],
           'FULL_minus_MSR_change_in_F1_effect':interaction[F]-interaction[M]}
    rows=[]
    for B in [2000,10000]:
        part=[dict(draws=B,contrast=k,**boot(v,B)) for k,v in tests.items()]
        holm(part,3,'p_plus','holm3_plus')
        rows+=part
    result=dict(previous=snapshots[0]['commit'],snapshot=snapshots[1]['commit'],unchanged=len(old),
                added=tid(M,5,'F1'),mean=score(M,5,'F1').mean(),split='test2690',seed=42,
                scope='Separate post hoc follow-up after k5 F1 delivery. No additional CONF pair.',rows=rows)
    save(here/'late_f1.json',result)
    print(result)
if __name__=='__main__':main(Path(sys.argv[1]))
