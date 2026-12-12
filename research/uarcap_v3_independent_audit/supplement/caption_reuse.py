"""Run after metric_dependence.py. All changes are descriptive and post hoc."""
from collections import Counter
from pathlib import Path
import csv, hashlib, json, lzma, sys
import numpy as np
out=Path(__file__).resolve().parent
root=Path(sys.argv[1])
a=root/'later/research/uarcap_v3_live_status/public_artifacts'
index=(a/'index.json').read_bytes()
assert hashlib.sha256(index).hexdigest()=='0c787165c5429468e71b685a8ca03babfbd48caf7f969efedad19cd7a1ac4160'
entries=json.loads(index)['entries']
q=(root/'ready/manifests/msrvtt_untouched2690.tsv').read_text().splitlines()
assert q==sorted(set(q)) and len(q)==2690
table=list(csv.DictReader((out/'K7_METRIC_REPLAY.csv').open(encoding='utf8')))
assert len(table)==14
def unpack(e,k):
    b=(a/e[k]).read_bytes()
    assert hashlib.sha256(b).hexdigest()==e[k+'_sha256']
    return json.loads(lzma.decompress(b))
def boot(v):
    r=np.random.default_rng(42)
    b=np.concatenate([v[r.integers(len(q),size=(100,len(q)))].mean(axis=1) for _ in range(20)])
    return [float(x) for x in np.percentile(b,[2.5,97.5])]
def summary(mask):
    return dict(n=int(mask.sum()),wins=int((d[mask]>1e-9).sum()),losses=int((d[mask]<-1e-9).sum()),
                delta_per_2690=float(d[mask].sum()/len(q)))
result=[]
for db in ['videoufo_full','msrvtt_orig']:
    arm={v['method']:v for v in table if v['database']==db}
    captions={};cider={};rouge={};meteor={}
    for m in arm:
        e,=[e for t,e in entries.items() if t.startswith(('p0__','p2__')) and t.endswith('__k7') and t.split('__')[1]==db and t.split('__')[2].split('_')[0].lower()==m.lower()]
        met=unpack(e,'metrics_xz')['splits']['test2690']
        p={x['image_name']:x['prediction'] for x in unpack(e,'prediction_xz')}
        captions[m]=[p[i] for i in q]
        for metric,target in [('cider',cider),('rouge_l',rouge),('meteor',meteor)]:
            target[m]=np.array([met['per_sample_'+metric][i] for i in q])
    for m,ref in [(x,'Original') for x in arm if x!='Original']+[('F5','F4')]:
        p,b=captions[m],captions[ref]
        cnt,base=Counter(p),Counter(b)
        n=len(p)
        diff=np.array(p)!=np.array(b)
        delta_len=np.array([len(x.split())-len(y.split()) for x,y in zip(p,b)])
        d=100*(cider[m]-cider[ref])
        assert np.max(abs(d[~diff]))<1e-9
        dr=rouge[m]-rouge[ref]
        dm=meteor[m]-meteor[ref]
        assert np.max(abs(dr[~diff]))<1e-9 and np.max(abs(dm[~diff]))<1e-9
        used=np.array([base[x]>0 for x in p])
        reused=np.array([cnt[x]>1 for x in p])
        old_reused=np.array([base[x]>1 for x in b])
        fields=['CIDEr_x100','ROUGE_L','METEOR','meteor_sentence_mean','Bleu_1','Bleu_2','Bleu_3','Bleu_4',
                'mean_space_words','distinct_captions','singletons','top10_uses','identical_video_pairs','pair_match_percent']
        changes={f:float(arm[m][f])-float(arm[ref][f]) for f in fields}
        z=dict(database=db,method=m,comparator=ref,n=n,changed=int(diff.sum()),delta=changes,
               rouge_pair_95=boot(dr),sentence_METEOR_pair_95=boot(dm),words_pair_95=boot(delta_len),
               length_changed_rows={'shorter':summary(delta_len<0),'equal':summary(diff&(delta_len==0)),'longer':summary(delta_len>0)},
               exact_text_changed_rows={'exists_in_comparator_elsewhere':summary(diff&used),'novel_to_comparator':summary(diff&~used)},
               paired_reuse={'newly_shared':summary(reused&~old_reused),'newly_unique':summary(old_reused&~reused),
                             'both_shared':summary(reused&old_reused),'both_unique':summary(~reused&~old_reused)})
        assert sum(v['n'] for v in z['length_changed_rows'].values())==z['changed']
        assert sum(v['n'] for v in z['paired_reuse'].values())==len(q)
        assert abs(sum(v['delta_per_2690'] for v in z['length_changed_rows'].values())-d.mean())<1e-8
        result.append(z)
        if m=='F5':print(db,ref,z)
(out/'K7_OUTPUT_CHANGE.json').write_text(json.dumps(dict(split='test2690',k=7,source='K7_METRIC_PROVENANCE.json',note='Post hoc paired per-video percentile intervals, B=2000, seed=42, uncorrected; no intervals for corpus METEOR or BLEU. Signed CIDEr contributions sum using n=2690 denominator.',rows=result),indent=2)+'\n',encoding='utf8',newline='\n')
