"""Read the full-precision paired scores and prepare slide inputs. No model call."""
from incremental import *
from recheck import boot
if __name__=='__main__':
    d=P(sys.argv[1])
    snap=read(out/'LATEST_SERVER_SNAPSHOT.json')
    live,ids,pred,refs,scores,rec,_=load(d)
    for f,h in snap['source_sha256'].items():
        assert sha((live/f).read_bytes())==h
    target=out/'PPT_READY_RESULTS'
    target.mkdir(exist_ok=True)
    rows=[]; msr=[]
    for db in [F,M]:
        for label in methods:
            item=dict(database=db,method=label)
            for s in ['test2690','dev300','test2990']:
                for k in [5,7]:
                    t=tid(db,k,label)
                    item[f'{s}_k{k}']=float(scores[s][t].mean()) if t in rec else None
            rows.append(item)
    for s in ids:
        for k in [5,7]:
            by={m:scores[s][tid(M,k,m)] for m in methods if tid(M,k,m) in rec}
            if 'F2A' in by and 'F2B' in by:
                by['F2_mean']=(by['F2A']+by['F2B'])/2
            for m,x in by.items():
                if m!='Original':
                    msr.append(dict(split=s,k=k,contrast=m+' - Original',**boot(x-by['Original'])))
    save('MSR_EXPLORATORY.json',dict(sha=snap['sha'],purpose='descriptive only, not CONF; pointwise percentiles, seed 42, 2000 draws, no multiplicity claim',rows=msr))
    save('PPT_READY_RESULTS/chart_data.json',dict(sha=snap['sha'],time=snap['beijing'],rows=rows))
    csvout('PPT_READY_RESULTS/RESULTS_WIDE.csv',[{k:round(v,4) if isinstance(v,float) else v for k,v in i.items()} for i in rows])
    print([x for x in msr if x['split']=='test2690'])
