"""Add the missing k7 confirmatory rows, then examine library transfer and k5 returns."""
from verify_new import here,checked,load,Path,sys,read,save,csvout,np
from incremental import tid,F,M,methods
import recheck as rr
from collections import Counter

def holm(rows, total, src, dst):
    assert total>=len(rows)
    mx=0
    for j,r in enumerate(sorted(rows,key=lambda z:z[src])):
        mx=max(mx,min(1.,(total-j)*r[src]))
        r[dst]=round(mx,8)

def boot(pair,n):
    rr.DRAWS=n
    return rr.boot(pair)

def run(directory):
    pin=read(here/'snapshot_170dfcc.json')
    assert checked(directory,pin['commit'])==pin['inputs']
    _,ids,pred,refs,scores,_,_=load(directory)
    old=read(here.parent/'QFES_INCREMENTAL_STATISTICAL_REPORT.json')
    assert old['available25']==14 and old['available29']==16
    sys.path.insert(0,str(directory.parent/'ready/research/uarcap_query_guided_selection/src'))
    from uarcap_qfes.stats_analysis import source_clustered_bootstrap_paired
    paired=[]; desc=[]; compare=[]; returns=[]; coupled=[]; transfer=[]
    for split,q in ids.items():
        n=len(q); x=scores[split]
        def a(db,m,k=7):
            if m=='F2':return (a(db,'F2A',k)+a(db,'F2B',k))/2
            return x[tid(db,k,m)]
        def cap(db,m,k=7):
            p=pred[tid(db,k,m)]
            return np.array([p[i] for i in q])
        for db in (F,M):
            for m in list(methods)+['F2']:
                y=a(db,m)
                desc.append(dict(split=split,db=db,method=m,n=n,mean=y.mean(),vs_orig7=(y-a(db,'Original')).mean(),vs_orig5=(y-a(db,'Original',5)).mean()))
        for B in (2000,10000):
            sub=[r.copy() for r in old['rows'] if r['split']==split and r['draws']==B and r['scope']!='post_hoc']
            for code,m in [('4','Original'),('5','F2'),('6','F1'),('7_F3','F3'),('7_F4','F4')]:
                v=a(M,'F5')-a(M,m)
                t=boot(v,B)
                if B==2000:
                    check=source_clustered_bootstrap_paired(dict(zip(q,v)),dict.fromkeys(q,0.),n_boot=B,seed=42,scale_factor=1.)
                    assert abs(check['p_two_sided']-t['p_raw'])<1e-8
                    assert abs(check['ci95_low']-t['lo'])<.00006 and abs(check['ci95_high']-t['hi'])<.00006
                sub.append(dict(split=split,draws=B,scope='available_protocol',contrast=code+'_'+M+'_k7',**t))
            part=[r for r in sub if r['scope']=='available_protocol']
            assert len(sub)==21 and len(part)==19
            for key in ('p_raw','p_plus'):
                holm(part,25,key,key+'_holm25')
                holm(sub,29,key,key+'_holm29')
            paired.extend(sub)
        if split!='test2690':continue
        def gain(db,m,base='Original'):return a(db,m)-a(db,base)
        def cross(m,base='Original'):return gain(F,m,base)-gain(M,m,base)
        xp={}
        for m in ['F1','F2A','F2B','F2','F3','F4','F5']:
            xp['library_gap_'+m]=cross(m)
        for m in ['F1','F2','F3','F4']:
            xp['library_gap_F5_vs_'+m]=cross('F5',m)
            assert np.allclose(xp['library_gap_F5_vs_'+m],cross('F5')-cross(m))
        for db in (F,M):
            for m in ('F1','F2','F3','F4','F5'):
                xp[db+'_'+m+'7_vs_Original5']=a(db,m)-a(db,'Original',5)
            xp[db+'_F2A_minus_F2B']=a(db,'F2A')-a(db,'F2B')
        xp['F5_FULL_vs_MSR_k7']=a(F,'F5')-a(M,'F5')
        xp['F5_FULL7_vs_MSR_Original7']=a(F,'F5')-a(M,'Original')
        xp['FULL_F5_7_vs_5']=a(F,'F5')-a(F,'F5',5)
        assert len(xp)==26
        for B in (2000,10000):
            rows=[dict(contrast=tag,draws=B,**boot(v,B)) for tag,v in xp.items()]
            holm(rows,len(xp),'p_plus','holm26_plus')
            compare.extend(rows)
        for db in (F,M):
            o5=cap(db,'Original',5);o7=cap(db,'Original')
            for m in list(methods)[1:]:
                y=cap(db,m); d=gain(db,m)
                masks={'same_7':y==o7,'back_to_5':(y!=o7)&(y==o5),
                       'other_when_5_7_differ':(y!=o7)&(y!=o5)&(o5!=o7),
                       'changed_stable_original':(y!=o7)&(o5==o7)}
                assert np.all(sum(masks.values())==1)
                assert np.max(abs(d[y==o7]))<1e-8
                for tag,mask in masks.items():
                    vals=d[mask]
                    returns.append(dict(db=db,method=m,group=tag,n=int(mask.sum()),wins=int(sum(vals>1e-10)),losses=int(sum(vals< -1e-10)),contribution=vals.sum()/n))
            for u,v in [('F5','F4'),('F5','F3'),('F5','F2A'),('F5','F2B'),('F2A','F2B')]:
                U=cap(db,u);V=cap(db,v)
                gu=gain(db,u);gv=gain(db,v)
                both=(U!=o7)&(V!=o7)
                coupled.append(dict(db=db,method=u,control=v,identical=int(sum(U==V)),same_as_orig=int(sum((U==o7)&(V==o7))),same_changed=int(sum(both&(U==V))),both_changed=int(sum(both)),diff=int(sum(U!=V)),one_changed=int(sum((U!=o7)^(V!=o7))),same_output_contribution_to_method_gain=gu[U==V].sum()/n,other_contribution=gu[U!=V].sum()/n,control_gain=gv.mean(),method_gain=gu.mean()))
        for m in list(methods)[1:]:
            f=cap(F,m)!=cap(F,'Original');g=cap(M,m)!=cap(M,'Original')
            for label,mask in [('FULL_only',f&~g),('MSR_only',g&~f),('both',f&g),('neither',~f&~g)]:
                u=gain(F,m)[mask];v=gain(M,m)[mask]
                transfer.append(dict(method=m,group=label,n=int(sum(mask)),full_sum_over_n=u.sum()/n,msr_sum_over_n=v.sum()/n,contrast_mass=(u-v).sum()/n,
                      both_positive=int(sum((u>1e-10)&(v>1e-10))),both_negative=int(sum((u< -1e-10)&(v< -1e-10))),opposite_signs=int(sum((u*v)<-1e-12))))
    save(here/'protocol_update.json',dict(commit=pin['commit'],source_of_unchanged=old['snapshot'],coverage='19/25 or 21/29. Pending comparisons reserved as p=1. No final claims.',seed=42,unit='video',rows=paired))
    for name,rows in [('k7_means',desc),('exploratory26',compare),('return_to_five',returns),('shared_outputs',coupled),('transfer',transfer)]:
        csvout(here/(name+'.csv'),rows)
    print('paired',len(paired),'exploratory',len(compare))
if __name__=='__main__':run(Path(sys.argv[1]))
