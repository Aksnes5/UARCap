"""CPU-only P5 consistency checks. Supply ../auditdata/later as first argument. Outputs JSON to stdout."""
from pathlib import Path as P
from collections import Counter
import ast, hashlib, json, lzma, sys
import numpy as np

snapshot=P(sys.argv[1])
data=snapshot.parent
live=snapshot/'research/uarcap_v3_live_status'
q=P('research/uarcap_query_guided_selection')
base,ready=[data/t/q for t in ('base','ready')]
sys.path.insert(0,str(ready/'src'))
from uarcap_qfes.adaptive_budget import (compute_exploratory_oracle_upper_bound,
    select_k_a2_marginal_info_gain,select_k_a1_query_relevance,calibrate_adaptive_policy_on_dev300)
from uarcap_qfes.asset_reuse import load_frozen_splits
def read(f):return json.loads(f.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def config(path):
    cfg=read(path/'configs/adaptive_budget_config.json')['finite_dev300_calibration_grid']
    src=(path/'src/uarcap_qfes/server_runner.py').read_text(encoding='utf8')
    a,=[n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.Assign)
        and any(getattr(t,'id','')=='cand_grid' for t in n.targets)]
    return cfg,ast.literal_eval(a.value)
cfg,rows=config(base)
assert (cfg,rows)==config(ready)
keys={'a1_abstain_sim':'a1_abstain_sim_thresholds','a1_rel_drop_ratio':'a1_marginal_rel_drop_ratios',
      'a2_novel_gain_min':'a2_novel_content_gain_thresholds','a3_joint_stop':'a3_joint_stop_thresholds'}
tasks={x['task_id']:x for x in read(live/'TASK_STATUS_FULL.json')['tasks']}
p5=tasks['p5__dev300_adaptive_calibrate_and_prep']
winner=p5['output_validation']['params']
assert winner in rows
report=dict(status_sha=sha((live/'TASK_STATUS_FULL.json').read_bytes()),
    code_grid=rows,config_grid=cfg,selected=p5['output_validation'],
    off_grid={k:winner[k] for k in keys if winner[k] not in cfg[keys[k]]},
    p5_finish=p5['finished_utc'],p2_prep_start=tasks['prep__p2_formal_qfes_assets']['started_utc'])
splits=load_frozen_splits(data/'ready')
probe=[dict(params=rows[0],dev300_cider=99,mean_k=3,evaluated_query_ids=splits['dev300'][:1]),
       dict(params=rows[1],dev300_cider=70,mean_k=3,evaluated_query_ids=splits['dev300'])]
report['synthetic_one_query_accepted']=calibrate_adaptive_policy_on_dev300(
    probe,splits['dev300_set'],rows[1])['params']==rows[0]
cases_file=live/'retrieval_case_analysis/ALL_CASES.json'
cases=read(cases_file)['cases']
assert len(cases)==len({c['case_id'] for c in cases})==40
report.update(cases_sha=sha(cases_file.read_bytes()),selected_case_replay={})
for name in ['videoufo','msrvtt']:
    blocks=[c['retrieval'][name] for c in cases]
    caps=[b['top_k']['k7'] for b in blocks]
    assert all(c==[a['caption'] for a in b['reranked_top20'][:7]] for c,b in zip(caps,blocks))
    sim=[{t['caption']:t['similarity_raw'] for t in b['raw_top20']} for b in blocks]
    sims=[[ss[t] for t in cc] for cc,ss in zip(caps,sim)]
    a1=[[select_k_a1_query_relevance(s,p['a1_abstain_sim'],p['a1_rel_drop_ratio']) for s in sims] for p in rows]
    a2=[[select_k_a2_marginal_info_gain(c,p['a2_novel_gain_min']) for c in caps] for p in rows]
    def compare(v):
        return dict(k_histogram=[dict(Counter(r)) for r in v],n_varying=sum(len(set(t))>1 for t in zip(*v)),
                    n_winner_vs_default_different=sum(a!=b for a,b in zip(v[rows.index(winner)],v[1])))
    report['selected_case_replay'][name]=dict(A1=compare(a1),A2=compare(a2))
art=live/'public_artifacts'
index=read(art/'index.json')['entries']
def extract(t):
    e=index[t]
    def verified(k):
        b=(art/e[k]).read_bytes()
        assert sha(b)==e[k+'_sha256']
        return b
    met=json.loads(lzma.decompress(verified('metrics_xz')))
    rec=json.loads(verified('receipt'))
    assert rec['task_id']==t
    assert met['prediction_sha256']==rec['prediction_sha256']==e['source_prediction_sha256']
    by={s:met['splits'][s]['per_sample_cider'] for s in ['dev300','test2690','test2990']}
    assert all(set(vals)==splits[s+'_set'] for s,vals in by.items())
    return by,rec['load_audit']['prompt_sha256']
fixed={k:extract(f'p0__videoufo_full__original__k{k}') for k in [1,3,5,7]}
fixed[0]=extract('p1__zero_text__none__k0')
adaptive=extract('p5__videoufo_full__a1_query_relevance_adaptive')
report['prompt_sha256']={str(k):v[1] for k,v in fixed.items()}
report['prompt_sha256']['FULL_A1']=adaptive[1]
report['oracle']={}
for s in ['test2690','dev300','test2990']:
    ids=splits[s]
    matrix={k:v[0][s] for k,v in fixed.items()}
    def describe(ks):
        official=compute_exploratory_oracle_upper_bound({k:matrix[k] for k in ks},ids)
        arr=np.array([[matrix[k][j] for k in ks] for j in ids])
        assert np.isfinite(arr).all()
        best=arr.max(axis=1)
        assert abs(official['oracle_mean_cider_x100']-best.mean()*100)<.000051
        tied=(arr==best[:,None])
        n_best=tied.sum(axis=1)
        return dict(mean=best.mean()*100,multiple_best=int((n_best>1).sum()),
                    strict_wins={str(k):int((tied[:,idx] & (n_best==1)).sum()) for idx,k in enumerate(ks)},
                    code_first_winner=official['oracle_k_distribution']),best
    a,u=describe([1,3,5,7])
    b,v=describe([0,1,3,5,7])
    z=np.array([matrix[0][i] for i in ids])
    report['oracle'][s]=dict(n=len(ids),positive_k=a,all_k=b,shift=(v-u).mean()*100,
                            k0_unique_best=int((z>u).sum()),k0_tied_best=int((z==u).sum()))
print(json.dumps(report,ensure_ascii=False,indent=2))
