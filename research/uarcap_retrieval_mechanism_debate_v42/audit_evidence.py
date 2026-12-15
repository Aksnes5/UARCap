"""CPU-only summaries of U0 and finite arithmetic examples. No fitting or model calls."""
import gzip, json, hashlib, os, collections, itertools, math
from pathlib import Path
from statistics import mean
r=Path(__file__).resolve().parent
d=Path(os.environ.get('UARCAP_AUDIT_DATA',r.parents[2]/'auditdata'))
u=d/'u015/research/uarcap_u0_evidence_recovery_20261215'
for line in (u/'SHA256SUMS.txt').read_text().splitlines():
    h,f=line.split(maxsplit=1)
    assert hashlib.sha256((u/f).read_bytes()).hexdigest()==h
a,t=[[x for x in map(json.loads,gzip.open(next(u.glob('*'+s+'*.gz')))) if x['scales']['U1']] for s in ['RECOVERED','VIDEO_POOL']]
assert (len(a),len(t))==(3150,709)
B=collections.defaultdict(list)
for x in a:
    assert x['new_prompt_tokens']==x['prompt_token_count']
    B[x['video_id']].append(x)
F={}
for w in t:
    v=w['video_id']
    assert len(w['base_captions'])==5 and B[v][0]['action_label']=='keep_original'
    F[v]=[]
    for x in B[v][1:]:
        key=x['candidate_video_id'],x['candidate_text'],x['candidate_rank']
        ids=[k for k in ('indb','crossdb') for z in w['raw_'+k+'_candidates'] if (z['video_id'],z['caption'],z['rank'])==key]
        assert len(ids)==1
        if ids[0]=='crossdb':
            assert x['delta_tokens']<=0
            F[v].append(x)
Y='utility_y_cider_x100'
T='new_prompt_tokens'
cap=sorted(xx[0][T] for xx in B.values())[math.ceil(.95*len(B))-1]
def summary(exact):
    rows={v:[x for x in xx if (x['delta_tokens']==0 if exact else max(B[v][0][T],x[T])<=cap)] for v,xx in F.items()}
    flat=sum(rows.values(),[])
    return dict(actions=len(flat),videos=sum(bool(xx) for xx in rows.values()),sources=len({x['source_anon_key'] for x in flat}),
                mean_action_tokens=mean(x[T] for x in flat),mean_base_tokens_on_actions=mean(x['orig_prompt_tokens'] for x in flat),
                positive=sum(x[Y]>0 for x in flat),negative=sum(x[Y]<0 for x in flat),
                both_rank_bands=sum(len({x['candidate_rank']<5 for x in xx})==2 for xx in rows.values()),
                both_bands_same_slot=sum(any(x['slot_index']==y['slot_index'] and x['candidate_rank']<5<=y['candidate_rank'] for x,y in itertools.permutations(xx,2)) for xx in rows.values()),
                oracle709=mean(max([0]+[x[Y] for x in xx]) for xx in rows.values()),
                uniform709=mean(mean([x[Y] for x in xx]) if xx else 0 for xx in rows.values()))
z=dict(U1=dict(videos=len(B),cap_p95=cap,base_over=sum(xx[0][T]>cap for xx in B.values()),exact=summary(True),cap=summary(False)))
# Idealized finite bands with h truly helpful texts. No estimate of real prevalence.
z['miss']=[dict(N=n,h=h,draws=m,miss=math.comb(n-h,m)/math.comb(n,m)) for n in [64,128] for h in [1,4,8] for m in [1,2,3]]
# Synthetic finite proof check, not a retrieval algorithm or experiment.
# Old corpus (0,1), added (2,3). Top two (2,0) replace item 1 by 2.
items=range(4)
paths=list(itertools.permutations(items,2))
rates=[4,2,5,3]
direction=[0,-1,1,0]
def prob(p,e=0):
    i,j=p
    a=[x*math.exp(e*y) for x,y in zip(rates,direction)]
    return a[i]*a[j]/sum(a)/(sum(a)-a[i])
def derivative(p):
    i,j=p
    return direction[i]+direction[j]-sum(x*y for x,y in zip(rates,direction))/sum(rates)-sum(rates[k]*direction[k] for k in items if k!=i)/(sum(rates)-rates[i])
def example(name,reward):
    values={p:reward(*p)*derivative(p) for p in paths}
    truth=sum(prob(p)*values[p] for p in paths)
    def var(pairs):
        assert abs(sum(p*x for p,x in pairs)-truth)<1e-10
        return sum(p*(x-truth)**2 for p,x in pairs)
    def swap(a,b):
        pairs=[]
        for p in paths:
            other=tuple({a:b,b:a}.get(i,i) for i in p)
            w=prob(p)/(prob(p)+prob(other))
            pairs.append((prob(p),w*values[p]+(1-w)*values[other]))
        return var(pairs)
    rloo=var([(prob(a)*prob(b),(reward(*a)-reward(*b))*(derivative(a)-derivative(b))/2) for a in paths for b in paths])
    def f(e):return sum(prob(p,e)*reward(*p) for p in paths)
    central=(f(1e-5)-f(-1e-5))/2e-5
    assert abs(central-truth)<1e-8
    single=var([(prob(p),values[p]) for p in paths])
    assert swap(1,2)<=single+1e-12
    return dict(case=name,gradient=truth,central=central,var_single=single,var_two_iid=single/2,var_rloo=rloo,var_real12=swap(1,2),var_placebo02=swap(0,2),var_placebo13=swap(1,3))
z['toy']=[example('same_event',lambda i,j:int(i in (1,2) or j in (1,2))),
          example('opposite',lambda i,j:int(i==2 or j==2)-int(i==1 or j==1)),
          example('role',lambda i,j:int(i==2 and j==0)-int(i==2 and j==3)),
          example('single',lambda i,j:int(i==0 and j==2))]
(r/'EVIDENCE_CHECK.json').write_bytes((json.dumps(z,indent=2,allow_nan=False)+'\n').encode())
