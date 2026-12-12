"""Read an authorized, immutable runtime copy. No model inference. Stdout is sanitized JSON only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import json, hashlib, re, argparse, sys
from pathlib import Path as P
from collections import Counter

def check(ok,msg):
    if not ok:raise ValueError(msg)
def unique(items):
    d={}
    for k,v in items:
        check(k not in d,"duplicate key")
        d[k]=v
    return d
def digest(b):return hashlib.sha256(b).hexdigest()
def fp(v):return digest(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())
def load(p,expected=None):
    b=p.read_bytes()
    check(not expected or digest(b)==expected,"SHA mismatch: "+p.name)
    return json.loads(b,object_pairs_hook=unique)
def extract(rt,index,token=None,n=2990,nd=300,*,bindings):
    check(fp(index)==bindings['receipt_index'],'unexpected receipt index')
    base=rt/'assets';grid=rt/'runs/dev300_qfes_grid'
    orig=load(base/'reranked/chain_a_full_original.json',index['p0__videoufo_full__original__k7']['ext_sha256'])
    def caps(row,k):
        c=row[0]
        check(len(c)>=k and all(isinstance(v,str) and v.strip() for v in c[:k]),'caption format')
        return c[:k]
    methods=('f4_visual_only','f5_qfes_joint')
    def table(k,m):
        fn=f'videoufo_full__{m}__k{k}'
        h=index['p2__'+fn]['ext_sha256']
        z=load(base/'qfes'/(fn+'.json'),h)
        check(len(z)==n and set(z)<=set(orig),'unexpected query set')
        check(all(len(r[0])==k for r in z.values()),'unexpected k')
        return z
    pairs={k:[table(k,m) for m in methods] for k in (5,7)}
    ids=set(pairs[5][0])
    check(fp(sorted(ids))==bindings['full_ids'],'different official IDs')
    check(all(set(t)==ids for pair in pairs.values() for t in pair),'query mismatch')
    output={'scope':'FULL','source_index_digest':fp(index),'token_mode':'local Vicuna' if token else 'UNKNOWN','span_trace':'UNKNOWN','by_k':{},'gate':{}}
    formal=rt/'runs/p2__videoufo_full__f5_qfes_joint__k7'
    formal_receipt=load(formal/'RUN_RECEIPT.json')
    check(formal_receipt['prediction_sha256']==bindings['formal_prediction'],'not the published prediction')
    check(formal_receipt['ext_sha256']==index['p2__videoufo_full__f5_qfes_joint__k7']['ext_sha256'],'formal evidence changed')
    def predictions(folder):
        rec=load(folder/'RUN_RECEIPT.json')
        z=load(folder/'generated_captions.json',rec['prediction_sha256'])
        by={row['image_name']:row for row in z}
        check(len(z)==len(by),'duplicate predictions')
        return by
    form=predictions(formal)
    check(set(form)==ids,'formal prediction coverage')
    gate=grid/'f5_dr20_a65'
    dev=set()
    if all(p.is_file() for p in (grid/'f5_dr20_a65_ext.json',gate/'RUN_RECEIPT.json',gate/'generated_captions.json')):
        rec=load(gate/'RUN_RECEIPT.json')
        devext=load(grid/'f5_dr20_a65_ext.json',rec['ext_sha256'])
        devpred=predictions(gate)
        dev=set(devpred)
        check(fp(sorted(dev))==bindings['dev_ids'],'different dev IDs')
        check(len(dev)==nd and dev==set(devext) and dev<=ids,'gate coverage')
        output['gate']=dict(n=len(dev),ID_set_hash=fp(sorted(dev)),same_evidence=sum(devext[i][0]==pairs[7][1][i][0] for i in dev),
            same_prediction=sum(devpred[i]['prediction']==form[i]['prediction'] for i in dev),
            same_refs=sum(devpred[i]['captions']==form[i]['captions'] for i in dev),
            same_config={k:rec.get(k)==formal_receipt.get(k) if k in rec and k in formal_receipt else None for k in ('inference_config_id','checkpoint_sha256','shard_resume_enabled')},
            same_load={k:rec.get('load_audit',{}).get(k)==formal_receipt.get('load_audit',{}).get(k) if k in rec.get('load_audit',{}) and k in formal_receipt.get('load_audit',{}) else None for k in ('model_eval_called','prompt_sha256','n_missing_keys')})
    else:output['gate']={'status':'UNKNOWN_missing_grid_artifact'}
    words=lambda c:Counter(re.findall("[a-z0-9']+",' '.join(c).lower()))
    for k,(a,b) in pairs.items():
        data=[]
        for i in sorted(ids):
            u,v,ref=caps(a[i],k),caps(b[i],k),caps(orig[i],k)
            row=dict(id_sha256=digest(i.encode()),same=u==v,dev_membership_if_grid_available=(i in dev if dev else None),
                original_words=sum(words(ref).values()),f4_words=sum(words(u).values()),f5_words=sum(words(v).values()),
                only_f4=sum((words(u)-words(v)).values()),only_f5=sum((words(v)-words(u)).values()),
                same_evidence_ids=a[i][2]==b[i][2],f4_hash=fp(u),f5_hash=fp(v))
            support=set(words(form[i]['captions']))
            only4=words(u)-words(v)
            only5=words(v)-words(u)
            row.update(supported_only_f4=sum(only4[w] for w in support),supported_only_f5=sum(only5[w] for w in support),
                       removed_words_f4=sum((words(ref)-words(u)).values()),removed_words_f5=sum((words(ref)-words(v)).values()),
                       changed_sentences=sum(str(l)!=str(r) for l,r in zip(u,v)))
            if token:
                x,y,t,base_n=map(token,[u,v,ref,[]])
                row.update(prompt_f4=x,prompt_f5=y,prompt_orig=t,removed_tokens_f4=t-x,removed_tokens_f5=t-y,
                           token_delta_f5_minus_f4=y-x,target=base_n+max(4*k,round(.8*max(1,t-base_n))))
            data.append(row)
        output['by_k'][str(k)]={'n':len(data),'same':sum(v['same'] for v in data),'rows':data}
    return output
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--runtime',type=P,required=True)
    ap.add_argument('--index',type=P,default=P(__file__).resolve().parents[1]/'QFES_RECEIPT_CHECK.json')
    ap.add_argument('--tokenizer',type=P)
    ap.add_argument('--prompt',type=P)
    args=ap.parse_args()
    check(bool(args.tokenizer)==bool(args.prompt),'supply both prompt and tokenizer, or neither')
    index=load(args.index)
    count=None
    if args.tokenizer:
        from transformers import LlamaTokenizer
        tok=LlamaTokenizer.from_pretrained(str(args.tokenizer),local_files_only=True)
        raw=args.prompt.read_bytes().replace(b'\r\n',b'\n')
        check(digest(raw)==index['p2__videoufo_full__f5_qfes_joint__k7']['prompt_sha256'],'unexpected prompt')
        template=raw.decode()
        def count(c):
            block='\n'+'\n'.join(s.strip() for s in c) if c else ''
            return len(tok.encode(template.format(block),add_special_tokens=False))
    bindings=load(P(__file__).resolve().parents[1]/'EXPORT_BINDINGS.json')
    print(json.dumps(extract(args.runtime,index,count,bindings=bindings),separators=(',',':')))
