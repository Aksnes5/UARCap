import json,sys,os,argparse
BASE='/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/EVCapCode/ext_data/pre'
sys.path.insert(0, os.path.join(BASE,'phrase/compute_word_weight'))
from simple_tokenizer import SimpleTokenizer as _Tokenizer
from pycocoevalcap.rouge.rouge import Rouge
import spacy
nlp=spacy.load('en_core_web_lg')
tok=_Tokenizer(); rouge=Rouge()

def extract_all_phrases(doc):
    noun_chunks=[(c.start_char,c.end_char,c.text) for c in doc.noun_chunks]
    phrases=[]; last=0; text=doc.text
    for s,e,ch in sorted(noun_chunks,key=lambda x:x[0]):
        if s>last: phrases.append(text[last:s].strip())
        phrases.append(ch); last=e
    if last<len(text): phrases.append(text[last:].strip())
    return [p for p in phrases if p], [ch for _,_,ch in noun_chunks]

def find_sub(large,subs):
    t=large; res=[]; pos=[]
    for sub in subs:
        n=len(t); m=len(sub); i=0
        while i<=n-m:
            if t[i:i+m]==sub: break
            i+=1
        if i!=0: res.append(t[:i]); pos.append(0)
        pos.append(1); t=t[i+m:]
    if t!=[]: res.append(t); pos.append(0)
    return res,pos

def segments(caption, phrases):
    no=[tok.encode(p) for p in phrases]; co=tok.encode(caption)
    result,pos=find_sub(co,no); seg=[]; ii=jj=0
    for p in pos:
        if p==1: seg.append(phrases[ii]); ii+=1
        else: seg.append(tok.decode(result[jj])); jj+=1
    return seg

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--top20'); ap.add_argument('--out'); ap.add_argument('--noun-out')
    a=ap.parse_args()
    d=json.load(open(a.top20))
    keys=sorted(d)
    noun_all={}; rerank={}
    for n,k in enumerate(keys):
        entries=d[k]; caps=[e['caption'] for e in entries]
        nouns=[]
        for c in caps:
            doc=nlp(c); _,np_=extract_all_phrases(doc); nouns.append(np_)
        noun_all[k]=nouns
        segs=[segments(c,nouns[i]) for i,c in enumerate(caps)]
        qs=[]
        for i in range(len(caps)):
            res={k:[' '.join(segs[i])]}; scores=[]
            for j in range(len(caps)):
                s,_=rouge.compute_score({k:segs[j]},res); scores.append(s)
            qs.append(sum(scores)/len(scores))
        idx=sorted(range(len(caps)),key=lambda i:(-qs[i],i))
        rerank[k]=[[caps[i] for i in idx],[qs[i] for i in idx],[entries[i].get('clip_ids',[]) for i in idx]]
        if (n+1)%100==0: print(n+1,'/',len(keys),flush=True)
    json.dump(noun_all,open(a.noun_out,'w'))
    json.dump(rerank,open(a.out,'w'),indent=1)
    print('DONE',len(rerank),flush=True)
if __name__=='__main__': main()
