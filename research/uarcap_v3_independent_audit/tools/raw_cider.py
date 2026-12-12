"""Recompute every distinct (video, prediction) per split. Supply the Stanford 3.4.1 jar as argument 3."""
from recheck import *
import math,subprocess,tempfile
def tokenize(texts,jar):
 x=sorted(set(texts))
 with tempfile.TemporaryDirectory() as tmp:
  p=P(tmp)/'captions.txt';p.write_bytes(('\n'.join(i.replace('\n',' ') for i in x)+'\n').encode())
  lines=subprocess.check_output(['java','-Xmx512m','-Dfile.encoding=UTF-8','-cp',jar,'edu.stanford.nlp.process.PTBTokenizer','-preserveLines','-lowerCase',str(p)]).decode().replace('\r','').split('\n')
 assert len(lines) in (len(x),len(x)+1)
 bad=set("'' ' `` ` -LRB- -RRB- -LCB- -RCB- . ? ! , : - -- ... ;".split())
 return {k:tuple(w for w in line.split() if w not in bad) for k,line in zip(x,lines)}
def grams(x):
 for n in range(1,5):
  yield from zip(*(x[j:] for j in range(n)))
def compute(keys,refs,preds,tokens):
 df=Counter()
 for key in keys:df.update({g for r in refs[key] for g in grams(tokens[r])})
 def vec(text):
  tt=tokens[text];v={};s=[0]*5
  for g,c in Counter(grams(tt)).items():
   w=c*math.log(len(keys)/max(1,df[g]));v[g]=w;s[len(g)]+=w*w
  return v,[math.sqrt(i) for i in s],max(0,len(tt)-1)
 def score(h,rs):
  a,u,l=vec(h);s=0.
  for b,v,k in rs:
   dot=[0.]*5
   for g,z in a.items():
    if g in b:dot[len(g)]+=min(z,b[g])*b[g]
   s+=math.exp(-(l-k)**2/72)*sum(d/(i*j) for d,i,j in zip(dot,u,v) if i*j)
  return 250*s/len(rs)
 ans={t:[] for t in preds}
 for key in keys:
  rs=[vec(t) for t in refs[key]];cache={}
  for t,p in preds.items():
   h=p[key]
   if h not in cache:cache[h]=score(h,rs)
   ans[t].append(cache[h])
 return ans
if __name__=='__main__':
 ids,pred,refs,scores,rec=inputs(*map(P,sys.argv[1:3]))
 toks=tokenize([v for p in pred.values() for v in p.values()]+[v for rr in refs.values() for v in rr],sys.argv[3])
 print('unique',len(toks),flush=True);allrows=[]
 for sn,keys in ids.items():
  res=compute(keys,refs,pred,toks)
  for t,x in res.items():
   delta=np.abs(scores[sn][t]-x)
   allrows.append(dict(split=sn,task=t,mean=float(np.mean(x)),max_error=float(delta.max()),different_gt_1e_7=int(sum(delta>1e-7))))
  print(sn,max(r['max_error'] for r in allrows),flush=True)
 csvout('RAW_CIDER_CHECK.csv',allrows)
