"""How much do the observed P0 and P4A scaling curves replicate within videos?"""
from verify_new import here,checked,Path,sys,read,save,csvout,np
from paired_followup import holm,boot
from recheck import sha
import json,lzma

def main(directory):
    pin=read(here/'snapshot_170dfcc.json')
    assert checked(directory,pin['commit'])==pin['inputs']
    folder=directory/'research/uarcap_v3_live_status/public_artifacts'
    index=read(folder/'index.json')['entries']
    ids=(directory.parent/'ready/manifests/msrvtt_untouched2690.tsv').read_text().splitlines()
    assert len(ids)==len(set(ids))==2690
    means=[];scores={};pred={};panels=[];tests={}
    for size in (10,100,500):
        for k in (5,7):
            for chain,prefix in [('A','p0__'),('B','p4a__chain_b_')]:
                name=f'{prefix}videoufo_{size}k__original__k{k}'
                e=index[name]
                def read_xz(key):
                    b=(folder/e[key]).read_bytes()
                    assert sha(b)==e[key+'_sha256']
                    return json.loads(lzma.decompress(b))
                z=read_xz('metrics_xz')['splits']['test2690']['per_sample_cider']
                assert sorted(z)==ids
                p={row['image_name']:row['prediction'] for row in read_xz('prediction_xz')}
                pred[chain,size,k]=np.array([p[i] for i in ids])
                x=scores[chain,size,k]=np.array([z[i]*100 for i in ids])
                means.append(dict(chain=chain,size_k=size,k=k,cider=x.mean()))
            a,b=[scores[c,size,k] for c in 'AB']
            same=pred['A',size,k]==pred['B',size,k]
            assert np.allclose(a[same],b[same])
            tests[f'{size}k_k{k}_B_minus_A']=b-a
            panels.append(dict(size_k=size,k=k,identical=int(same.sum()),changed=int((~same).sum()),mean_abs=float(abs(a-b).mean()),signed_B_minus_A=float((b-a).mean()),max_abs=float(abs(a-b).max())))
    for chain in 'AB':
        for size in (10,100,500):
            tests[f'{chain}_{size}k_7_minus_5']=scores[chain,size,7]-scores[chain,size,5]
        for k in (5,7):
            for u,v in ((10,100),(100,500),(10,500)):
                tests[f'{chain}_{u}to{v}_k{k}']=scores[chain,v,k]-scores[chain,u,k]
    traj=[]
    for k in (5,7):
        for u,v in ((10,100),(100,500),(10,500)):
            a,b=[tests[f'{c}_{u}to{v}_k{k}'] for c in 'AB']
            tests[f'interaction_B_minus_A_{u}to{v}_k{k}']=b-a
            def sign(z):return np.where(abs(z)<1e-10,0,np.sign(z))
            groups=sign(a)*sign(b)
            traj.append(dict(k=k,start_k=u,end_k=v,agree=int(sum(groups>0)),opposite=int(sum(groups<0)),tie_either=int(sum(groups==0)),corr=float(np.corrcoef(a,b)[0,1])))
    for size in (10,100,500):
        tests[f'interaction_B_minus_A_{size}k_7_minus_5']=tests[f'B_{size}k_7_minus_5']-tests[f'A_{size}k_7_minus_5']
    tests['mean_six_7_minus_5']=np.mean([tests[f'{c}_{size}k_7_minus_5'] for c in 'AB' for size in (10,100,500)],axis=0)
    assert len(tests)==34
    rows=[]
    for B in (2000,10000):
        items=[dict(contrast=tag,draws=B,**boot(v,B)) for tag,v in tests.items()]
        holm(items,len(items),'p_plus','holm34_plus')
        rows.extend(items)
    save(here/'chain_replication.json',dict(snapshot=pin['commit'],split='test2690',means=means,panels=panels,trajectories=traj,
        scope='post hoc, 34 within-video contrasts, seed 42, fixed observed A/B draws. No inference to unseen chains.',rows=rows))
    print(len(rows),rows[-1])
if __name__=='__main__':main(Path(sys.argv[1]))
