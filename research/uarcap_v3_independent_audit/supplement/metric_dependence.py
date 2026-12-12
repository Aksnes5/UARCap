"""Independent k=7 secondary-metric and caption-reuse checks. Run with Python -B and Java on PATH."""
from collections import Counter
from pathlib import Path
import csv, hashlib, json, lzma, subprocess, sys
import numpy as np
root, tools, pkg = [Path(x).resolve() for x in sys.argv[1:4]]
out = Path(__file__).resolve().parent
sys.path[:0] = [str(tools),str(pkg.parent)]
from raw_cider import tokenize
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.bleu.bleu import Bleu

def sha(b):
    return hashlib.sha256(b).hexdigest()
def rows(name,rs):
    with (out/name).open("w",encoding="utf8",newline="") as w:
        o=csv.DictWriter(w,fieldnames=list(rs[0]),lineterminator="\n")
        o.writeheader()
        o.writerows(rs)
def pull(x,k):
    b=(a/x[k]).read_bytes()
    assert sha(b)==x[k+"_sha256"]
    return json.loads(lzma.decompress(b) if k.endswith("_xz") else b)
a=root/'later/research/uarcap_v3_live_status/public_artifacts'
snapshot='170dfccb4e14be423ea1fe00d3ef41bbd4df4e1b'
index=(a/'index.json').read_bytes()
assert sha(index)=='0c787165c5429468e71b685a8ca03babfbd48caf7f969efedad19cd7a1ac4160'
entries=json.loads(index)['entries']
q=(root/'ready/manifests/msrvtt_untouched2690.tsv').read_text().splitlines()
assert len(q)==2690 and q==sorted(set(q))
refs={};pred={};score={};series={}
names=['Original','F1','F2A','F2B','F3','F4','F5']
types=['original','f1_whole_budget','f2a_random_span_seedA','f2b_random_span_seedB','f3_consensus_only','f4_visual_only','f5_qfes_joint']
for db in ['videoufo_full','msrvtt_orig']:
    for m,typ in zip(names,types):
        key=('p0' if m=='Original' else 'p2')+'__'+db+'__'+typ+'__k7'
        x=entries[key]
        met=pull(x,'metrics_xz')
        p=pull(x,'prediction_xz')
        assert sha(lzma.decompress((a/x['prediction_xz']).read_bytes()))==met['prediction_sha256']==x['source_prediction_sha256']==pull(x,'receipt')['prediction_sha256']
        assert len(p)==len(set(t['image_name'] for t in p))==2990
        p={t['image_name']:t for t in p}
        if not refs:
            refs={i:p[i]['captions'] for i in q}
        assert all(p[i]['captions']==refs[i] for i in q)
        pred[db,m]={i:p[i]['prediction'] for i in q}
        score[db,m]=s=met['splits']['test2690']
        assert s['n_queries']==2690
        for metric in ['cider','rouge_l','meteor']:
            values=s['per_sample_'+metric]
            assert sorted(values)==q
            series[db,m,metric]=np.array([values[i] for i in q])
        for metric,field,scale in [('cider','CIDEr_x100',100),('rouge_l','ROUGE_L',1)]:
            assert abs(scale*series[db,m,metric].mean()-s[field])<(.000051 if scale==100 else .00000051)

jar=pkg/'meteor/meteor-1.5.jar'
ptb=pkg/'tokenizer/stanford-corenlp-3.4.1.jar'
pfile=pkg/'meteor/data/paraphrase-en.gz'
files={str(f.relative_to(pkg)):sha(f.read_bytes()) for f in [jar,ptb,pfile,pkg/'bleu/bleu.py',pkg/'bleu/bleu_scorer.py',pkg/'rouge/rouge.py']}
assert files[str(jar.relative_to(pkg))]=='1e57b4c72c0830ebe68558f1c799a624e96cbc1b6045c9f6330e26dcff6eafc2'
assert files[str(ptb.relative_to(pkg))]=='2fcb91bb7a111f93d71e264f4ee0e3afd19ba0dde6d21b38605088df9e940399'
tokens=tokenize([v for rr in refs.values() for v in rr]+[v for pp in pred.values() for v in pp.values()],str(ptb))
norm={v:' '.join(t) for v,t in tokens.items()}
rr={i:[norm[v] for v in refs[i]] for i in q}
hp={k:{i:[norm[v]] for i,v in pp.items()} for k,pp in pred.items()}
cache={};rg=Rouge();agg=[]
with subprocess.Popen(['java','-Xmx1500m','-Dfile.encoding=UTF-8','-jar',str(jar),'-','-','-stdio','-l','en','-norm'],
                      cwd=jar.parent,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8') as java:
    def send(line):
        assert '\n' not in line
        java.stdin.write(line+'\n')
        java.stdin.flush()
    def receive():
        line=java.stdout.readline().strip()
        if not line:raise RuntimeError('METEOR process stopped')
        return line
    for (db,m),h in hp.items():
        for i in q:
            text=h[i][0]
            if (i,text) in cache:continue
            assert '|||' not in text and all('|||' not in s for s in rr[i])
            send(' ||| '.join(['SCORE',*rr[i],text]))
            cache[i,text]=(receive(),rg.calc_score(h[i],rr[i]))
        send('EVAL ||| '+' ||| '.join(cache[i,h[i][0]][0] for i in q))
        segment=np.array([float(receive()) for _ in q])
        meteor=float(receive())
        rouge=np.array([cache[i,h[i][0]][1] for i in q])
        bleu,_=Bleu(4).compute_score(rr,h,verbose=0)
        s=score[db,m]
        f=Counter(pred[db,m].values())
        n=len(q)
        line=dict(database=db,method=m,CIDEr_x100=s['CIDEr_x100'],METEOR=s['METEOR'],meteor_sentence_mean=float(segment.mean()),
                  ROUGE_L=s['ROUGE_L'],**{'Bleu_'+str(k):s['Bleu_'+str(k)] for k in range(1,5)},
                  mean_space_words=float(np.mean([len(v.split()) for v in pred[db,m].values()])),
                  distinct_captions=len(f),singletons=sum(v==1 for v in f.values()),top10_uses=sum(v for _,v in f.most_common(10)),
                  identical_video_pairs=sum(v*(v-1)//2 for v in f.values()),
                  pair_match_percent=100*sum(v*(v-1) for v in f.values())/(n*(n-1)),
                  meteor_abs_error_corpus=abs(meteor-s['METEOR']),meteor_max_error_sample=float(max(abs(segment-series[db,m,'meteor']))),
                  rouge_max_error_sample=float(max(abs(rouge-series[db,m,'rouge_l']))),
                  bleu_max_error=max(abs(s['Bleu_'+str(k)]-b) for k,b in enumerate(bleu,1)))
        agg.append(line)
        print(m,db,line['meteor_abs_error_corpus'],line['meteor_max_error_sample'],line['rouge_max_error_sample'],line['bleu_max_error'],flush=True)
    java.stdin.close()
    java.wait(timeout=30)
    assert java.returncode==0
rows('K7_METRIC_REPLAY.csv',agg)
(out/'K7_METRIC_PROVENANCE.json').write_text(json.dumps(dict(snapshot=snapshot,index_sha256=sha(index),unique_query_prediction_pairs=len(cache),split='test2690',library_files=files),indent=2)+'\n',encoding='utf8',newline='\n')
