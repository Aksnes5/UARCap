import os,sys,csv,json,time,argparse
import numpy as np, torch, torch.nn.functional as F
ROOT='/home/bn/videoufo_research'; XCLIP='/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP'
CKPT=os.path.join(XCLIP,'modelpth/k600_16_16.pth')
EMB=os.path.join(ROOT,'embeddings/videoufo_brief_text_fp16.npy')
QEMB=os.path.join(ROOT,'embeddings/msrvtt_test_video_xclip_faithful_v2_video_fp16.npy')
QIMG=os.path.join(ROOT,'embeddings/msrvtt_test_video_xclip_faithful_v2_imgfeat_fp16.npy')
QIDS=os.path.join(ROOT,'embeddings/msrvtt_test_video_xclip_faithful_v2_ids.txt')
CSV_PATH='/home/bn/datasets/VideoUFO/metadata/VideoUFO.csv'
SCALES=['10k','50k','100k','250k','500k','full']
class L:
 def info(self,m): pass
def load_meta():
    csv.field_size_limit(10**9); ids=[]; brief=[]; topic=[]
    with open(CSV_PATH,newline='',encoding='utf-8-sig') as f:
        r=csv.reader(f); h=next(r); i_id=h.index('ID'); i_b=h.index('Brief Caption'); i_t=h.index('Topic')
        for row in r:
            if row: ids.append(row[i_id]); brief.append(row[i_b].strip()); topic.append((row[i_t].strip().lower() or 'unknown'))
    return ids,brief,topic
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--query-ids-file',default=None); ap.add_argument('--out-dir',required=True); ap.add_argument('--B',type=int,default=8); ap.add_argument('--C',type=int,default=100000); ap.add_argument('--validate',action='store_true')
    a=ap.parse_args(); os.makedirs(a.out_dir,exist_ok=True)
    ids,brief,topic=load_meta(); id2row={c:i for i,c in enumerate(ids)}
    full_ids=[l.split('\t')[0] for l in open(os.path.join(ROOT,'manifests/clips_full.tsv')) if not l.startswith('clip_id')]
    scale_sets={}
    for s in SCALES:
        path=os.path.join(ROOT,f'manifests/clips_{s}.tsv')
        scale_sets[s]={l.split('\t')[0] for l in open(path) if not l.startswith('clip_id')}
    groups={}; order=[]
    for cid in full_ids:
        b=brief[id2row[cid]]
        if b not in groups: groups[b]=[]; order.append(b)
        groups[b].append(cid)
    for k in groups: groups[k].sort()
    rep_rows=np.array([id2row[groups[k][0]] for k in order],dtype=np.int64)
    member={s:np.array([any(c in scale_sets[s] for c in groups[k]) for k in order],dtype=bool) for s in SCALES}
    idx_by_scale={s:np.nonzero(member[s])[0] for s in SCALES}
    print('groups',len(order),{s:len(idx_by_scale[s]) for s in SCALES},flush=True)
    E=np.load(EMB,mmap_mode='r'); X=torch.from_numpy(np.asarray(E[rep_rows],dtype=np.float16)).cuda()
    all_ids=open(QIDS).read().splitlines(); pos={q:i for i,q in enumerate(all_ids)}
    if a.query_ids_file:
        qsel=[l.strip() for l in open(a.query_ids_file) if l.strip()]; qidx=[pos[q] for q in qsel]
        qids=qsel
    else:
        qidx=list(range(len(all_ids))); qids=all_ids
        if a.limit: qidx=qidx[:a.limit]; qids=qids[:a.limit]
    Q=torch.from_numpy(np.load(QEMB)[qidx]).cuda(); Q=F.normalize(Q.float(),dim=1).half()
    QI=torch.from_numpy(np.load(QIMG)[qidx]).cuda().half()
    sys.path.insert(0,XCLIP); os.chdir(XCLIP); import clip
    from models import xclip_all as xclip
    sd=torch.load(CKPT,map_location='cpu')['model']
    model=xclip.build_model(sd,T=16,droppath=0.,use_checkpoint=False,logger=L(),prompts_alpha=0.1,prompts_layers=2,use_cache=True,mit_layers=1,text_batch_size=0).cuda().eval()
    print('model loaded',flush=True); N=X.shape[0]
    # running top20 per scale per query
    best={s:{'v':torch.full((len(qids),20),-1e9,device='cuda'),'i':torch.zeros((len(qids),20),dtype=torch.long,device='cuda')} for s in SCALES}
    t0=time.time()
    for qs in range(0,len(qids),a.B):
        b=min(a.B,len(qids)-qs); qv=Q[qs:qs+b]; img=QI[qs:qs+b]
        cur={s:{'v':torch.full((b,20),-1e9,device='cuda'),'i':torch.zeros((b,20),dtype=torch.long,device='cuda')} for s in SCALES}
        for st in range(0,N,a.C):
            xc=X[st:st+a.C].unsqueeze(0).expand(b,-1,-1)
            with torch.no_grad(), torch.cuda.amp.autocast():
                tf=xc+model.prompts_generator(xc,img)
                sc=torch.bmm(qv.unsqueeze(1),F.normalize(tf.float(),dim=2).transpose(1,2)).squeeze(1)  # [b,C]
            for s in SCALES:
                ids_s=idx_by_scale[s]; sel_local=[i for i in ids_s if st<=i<st+a.C]
                if not sel_local: continue
                cols=[i-st for i in sel_local]
                sub=sc[:,cols]
                v,i=torch.topk(sub,min(20,sub.shape[1]),dim=1)
                i=torch.tensor(cols,device='cuda')[i] + st
                av=torch.cat([cur[s]['v'],v],dim=1); ai=torch.cat([cur[s]['i'],i],dim=1)
                cur[s]['v'],sel=torch.topk(av,20,dim=1); cur[s]['i']=torch.gather(ai,1,sel)
        for s in SCALES:
            av=torch.cat([best[s]['v'][qs:qs+b],cur[s]['v']],dim=1); ai=torch.cat([best[s]['i'][qs:qs+b],cur[s]['i']],dim=1)
            best[s]['v'][qs:qs+b],sel=torch.topk(av,20,dim=1); best[s]['i'][qs:qs+b]=torch.gather(ai,1,sel)
        print('batch',qs+b,'/',len(qids),f'{time.time()-t0:.1f}s',flush=True)
    for s in SCALES:
        out={}
        for qi,qid in enumerate(qids):
            key=f'datasets/MSRVTT-v2/videos/{qid}.mp4'
            idxs=best[s]['i'][qi].cpu().tolist(); vals=best[s]['v'][qi].float().cpu().tolist()
            entries=[]
            for gi,val in zip(idxs,vals):
                cap=order[gi]
                entries.append({'caption':cap,'score':float(val),'clip_ids':groups[cap],'topics':sorted({topic[id2row[c]] for c in groups[cap]})})
            out[key]=entries
        json.dump(out,open(os.path.join(a.out_dir,f'external_test_{s}_top20.json'),'w'),indent=1)
        print('saved',s,len(out),flush=True)
if __name__=='__main__': main()
