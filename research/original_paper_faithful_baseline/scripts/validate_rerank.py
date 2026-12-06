import json,sys,os
BASE='/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/EVCapCode/ext_data/pre'
sys.path.insert(0, os.path.join(BASE,'phrase'))
sys.path.insert(0, os.path.join(BASE,'phrase/compute_word_weight'))
from simple_tokenizer import SimpleTokenizer as _Tokenizer
from pycocoevalcap.rouge.rouge import Rouge
# captions taken from params
# input captions source used for ROUGE file
params=json.load(open('/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/EVCapCode/ext_data/msrvtt_train_allGT_avg_frames_xclip_retrieve_20_captions_no_duplicate_sim_scores_with_video_ids.json'))
noun=json.load(open(os.path.join(BASE,'phrase/msrvtt_xclip_retrieve_20_captions_no_duplicate_noun_phrases.json')))
out=json.load(open('/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/EVCapCode/ext_data/rerank_sentence_by_sentence_as_inference_rouge_quality_no_duplicate_with_video_ids.json'))
tok=_Tokenizer(); rouge=Rouge()
def find_sub(large,subs):
    t=large; results=[]; pos=[]
    for sub in subs:
        n=len(t); m=len(sub); i=0
        while i<=n-m:
            if t[i:i+m]==sub: break
            i+=1
        if i!=0: results.append(t[:i]); pos.append(0)
        pos.append(1); t=t[i+m:]
    if t!=[]: results.append(t); pos.append(0)
    return results,pos
def caption_segments(caption, phrases):
    noun_onehot=[tok.encode(p) for p in phrases]
    cap_onehot=tok.encode(caption)
    result,pos=find_sub(cap_onehot,noun_onehot)
    seg=[]; ii=jj=0
    for p in pos:
        if p==1: seg.append(phrases[ii]); ii+=1
        else: seg.append(tok.decode(result[jj])); jj+=1
    return seg
def quality_vector(key):
    caps=params[key][0]
    segs=[caption_segments(c, noun[key][i]) for i,c in enumerate(caps)]
    qs=[]
    for i in range(len(caps)):
        res_seg=segs[i]; res={key:[' '.join(res_seg)]}
        scores=[]
        for j in range(len(caps)):
            gts={key:segs[j]}
            s,_=rouge.compute_score(gts,res)
            scores.append(s)
        qs.append(sum(scores)/len(scores))
    return qs
for key in ['datasets/MSRVTT-v2/videos/video0.mp4','datasets/MSRVTT-v2/videos/video7010.mp4','datasets/MSRVTT-v2/videos/video7011.mp4']:
    caps=params[key][0]; q=quality_vector(key)
    idx=sorted(range(len(caps)), key=lambda i:(-q[i],i))
    orig=out[key]
    topc=[caps[i] for i in idx[:7]]; tops=[round(q[i],6) for i in idx[:7]]
    print('KEY',key)
    print(' orig caps',orig[0][:5]); print(' calc caps',topc[:5])
    print(' orig scores',[round(float(x),6) for x in orig[1][:5]]); print(' calc scores',tops[:5])
    print(' match7', topc==orig[0][:7])
