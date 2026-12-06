import json,sys,os
OUR='/home/bn/uarcap_original_baseline_runtime/retrieval_validate'
HIST='/home/bn/videoufo_research'
SCALES=['10k','50k','100k','250k','500k','full']
def norm(c): return c.strip().lower()
def ours(scale):
    d=json.load(open(f'{OUR}/external_test_{scale}_top20.json'))
    return {k:[e['caption'] for e in v] for k,v in d.items()}, d
def hist(scale):
    if scale=='full':
        d=json.load(open(f'{HIST}/external/external_test_top20.json'))
        return {k:[e['caption'] for e in v] for k,v in d.items()}, d
    d=json.load(open(f'{HIST}/retrieval/top20_{scale}_exact_dedup.json'))
    return {f"datasets/MSRVTT-v2/videos/{e['query']}.mp4":[x['caption'] for x in e['top20']] for e in d}, d
for s in SCALES:
    o,od=ours(s); h,hd=hist(s)
    keys=sorted(set(o)&set(h)); 
    top1=sum(norm(o[k][0])==norm(h[k][0]) for k in keys if o[k] and h[k])
    top5=sum(len({norm(x) for x in o[k][:5]} & {norm(x) for x in h[k][:5]}) for k in keys)
    top20=sum(len({norm(x) for x in o[k][:20]} & {norm(x) for x in h[k][:20]}) for k in keys)
    same=sum(set(map(norm,o[k][:20]))==set(map(norm,h[k][:20])) for k in keys)
    print(f'{s}: keys={len(keys)} top1={top1}/{len(keys)} top5_overlap={top5}/{5*len(keys)} top20_overlap={top20}/{20*len(keys)} set_equal={same}/{len(keys)}')
