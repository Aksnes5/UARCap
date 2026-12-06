import json,argparse
ap=argparse.ArgumentParser(); ap.add_argument('--top20'); ap.add_argument('--rerank'); ap.add_argument('--out')
a=ap.parse_args()
top=json.load(open(a.top20)); rr=json.load(open(a.rerank)); out={}
for k in rr:
    caps=rr[k][0]; entries=top[k]
    # map caption -> score, consuming duplicates in order
    from collections import defaultdict
    pools=defaultdict(list)
    for e in entries: pools[e['caption']].append(float(e['score']))
    sims=[]
    for c in caps:
        sims.append(pools[c].pop(0) if pools[c] else 0.0)
    out[k]=[caps,sims]
json.dump(out,open(a.out,'w'),indent=1)
print('SIMS',len(out))
