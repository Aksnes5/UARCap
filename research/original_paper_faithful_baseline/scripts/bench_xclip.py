import os,sys,time,json,torch,numpy as np
import torch.nn.functional as F
ROOT='/home/bn/videoufo_research'
XCLIP='/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP'
CKPT=os.path.join(XCLIP,'modelpth/k600_16_16.pth')
EMB=os.path.join(ROOT,'embeddings/videoufo_brief_text_fp16.npy')
QEMB=os.path.join(ROOT,'embeddings/msrvtt_test_video_xclip_faithful_v2_video_fp16.npy')
QIMG=os.path.join(ROOT,'embeddings/msrvtt_test_video_xclip_faithful_v2_imgfeat_fp16.npy')
class L:
 def info(self,m): pass
sys.path.insert(0,XCLIP); os.chdir(XCLIP)
import clip
from models import xclip_all as xclip
sd=torch.load(CKPT,map_location='cpu')['model']
model=xclip.build_model(sd,T=16,droppath=0.,use_checkpoint=False,logger=L(),prompts_alpha=0.1,prompts_layers=2,use_cache=True,mit_layers=1,text_batch_size=0).cuda().eval()
E=np.load(EMB,mmap_mode='r'); X=torch.from_numpy(np.asarray(E)).cuda().half()
Q=torch.from_numpy(np.load(QEMB)).cuda(); Q=F.normalize(Q.float(),dim=1).half()
QI=torch.from_numpy(np.load(QIMG)).cuda().half()
N=X.shape[0]; print('candidates',N,'queries',Q.shape[0],flush=True)
def run(B,C,nq=5):
    torch.cuda.synchronize(); t0=time.time(); total=0
    for qs in range(0,nq,B):
        b=min(B,nq-qs)
        qv=Q[qs:qs+b]; img=QI[qs:qs+b].half()
        best_v=torch.full((b,20),-1e4,device='cuda'); best_i=torch.zeros((b,20),dtype=torch.long,device='cuda')
        for s in range(0,N,C):
            xc=X[s:s+C].unsqueeze(0).expand(b,-1,-1)
            with torch.no_grad(), torch.cuda.amp.autocast():
                tf=xc+model.prompts_generator(xc,img)
                sc=torch.bmm(qv.unsqueeze(1),F.normalize(tf.float(),dim=2).transpose(1,2)).squeeze(1)
            v,i=torch.topk(sc,20,dim=1); i=i+s
            av=torch.cat([best_v,v],dim=1); ai=torch.cat([best_i,i],dim=1)
            best_v,sel=torch.topk(av,20,dim=1); best_i=torch.gather(ai,1,sel)
        total+=b
    torch.cuda.synchronize(); dt=time.time()-t0
    print(f'B={B} C={C} q={total} time={dt:.2f}s per_q={dt/total:.3f}s',flush=True)
    return dt/total
for C in (50000,100000,200000):
    for B in (1,2,4,8):
        try: run(B,C)
        except RuntimeError as e:
            print('OOM',B,C,str(e)[:120],flush=True); torch.cuda.empty_cache()
