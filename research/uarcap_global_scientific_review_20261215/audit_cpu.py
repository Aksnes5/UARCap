"""Read-only on input snapshots. No GPU, no training. See REPRODUCE.md."""
from pathlib import Path as P
import json, csv, hashlib, collections, itertools, zipfile, lzma, random, re
r=P(__file__).resolve().parent
d=r.parents[2]/'auditdata'
s=d/'v2/research/uarcap_next_method_v2'
v=d/'res2/research/uarcap_v2_results/results_delivery_20261215'
v1=d/'res1/research/uarcap_next_method_results/results_delivery_20261214'
l=d/'live15/research/uarcap_v3_live_status'
j=lambda f:json.loads(f.read_bytes())
sha=lambda a:hashlib.sha256(a).hexdigest()
def save(f,z):(r/f).write_bytes((json.dumps(z,ensure_ascii=False,indent=2)+'\n').encode())
def table(f,rows):
 with (r/f).open('w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def rec(name):return j(next((v/'task_receipts').glob('v2_'+name+'*.json')))
def checks():
 out={}
 for base in [v1,v]:
  files=j(base/'DELIVERY_MANIFEST.json')['files']
  for p,h in files.items():
   assert (base/p).resolve().is_relative_to(base.resolve())
   assert sha((base/p).read_bytes())==(h if isinstance(h,str) else h['sha256']),p
  out[base.name]=len(files)
 z=(s/'SHA256SUMS.txt').read_text('utf8').splitlines()
 out['v2_freeze']=dict(total=len(z),mismatches=[p for h,p in (a.split(maxsplit=1) for a in z) if sha((s/p).read_bytes())!=h])
 summary=j(v/'V2_RESULTS_SUMMARY.json');gate=j(v/'V2_GATE_RESULTS.json')['tasks'];hold=j(v/'V2_RESEARCH_HOLD.json')
 budget=j(v/'V2_GPU_BUDGET_REPORT.json')
 assert gate==summary['gate_results'] and budget['per_task']==summary['tasks']
 assert hold['hold_status']==summary['hold_status']=='HOLD_SCIENCE_EXHAUSTED'
 tasks=summary['tasks'];states=collections.Counter(t['state'] for t in tasks)
 assert states==summary['task_state_counts']==hold['task_state_counts']
 dag={t['task_id']:t for t in j(s/'V2_EXPERIMENT_DAG.json')['tasks']}
 assert set(dag)==set(gate)==set(hold['task_summary'])=={a['task_id'] for a in tasks}
 rows=[];md=(v/'V2_RESULTS_SUMMARY.md').read_text('utf8')
 for t in tasks:
  k=t['task_id'];h=hold['task_summary'][k]
  assert all(t[u]==val for u,val in h.items())
  assert all(t[a]==gate[k][a] for a in ['state','scientific_outcome'])
  line=next(x for x in md.splitlines() if ('`'+k+'`') in x)
  assert t['state'] in line and str(t['scientific_outcome']) in line and float(line.split('|')[-3])==t['effective_gpu_hours']
  f=v/'task_receipts'/(k+'.json')
  assert f.is_file()==(t['state']!='SKIPPED_BY_GATE')
  if f.is_file():
   q=j(f)
   if k.startswith('v2_s0'):
    assert q==j(v/'V2_ENV_ACCEPTANCE_REPORT.json') and len(q['steps'])==13 and all(a['status']=='PASS' for a in q['steps'].values())
   else:
    assert all(t[a]==q[a] for a in ['state','scientific_outcome','task_id','effective_gpu_hours','model_load_hours'])
    for field in gate[k]:
     if field in q:assert q[field]==gate[k][field]
  rows.append({a:t[a] for a in ['task_id','state','scientific_outcome','effective_gpu_hours','model_load_hours']}|dict(receipt=int(f.is_file()),planned_h=dag[k]['est_gpu_hours'],planned_generations=dag[k]['work_ledger']['unique_generations']))
 table('V2_TASK_CHECK.csv',rows)
 b=budget['timing_breakdown_hours']
 assert summary['timing_breakdown_hours']==b
 for a,k in [('effective_gpu_hours','effective_gpu_compute_hours'),('retry_gpu_hours','technical_failure_retry_hours'),('model_load_hours','model_load_hours'),('gpu_wait_hours','gpu_wait_hours')]:
  assert abs(sum(t[a] for t in tasks)-b[k])<1e-7
 out.update(states=states,hours=b,planned_executed=sum(t['planned_h'] for t in rows if t['receipt']),receipts=sum(t['receipt'] for t in rows))
 out['old_same_receipts']=sum(f.read_bytes()==(d/'early1'/f.relative_to(d/'res1')).read_bytes() for f in (v1/'task_receipts').glob('*.json'))
 out['prior_assets']={}
 for old in ['older14','older15','live15']:
  root=d/old/'research/uarcap_v3_live_status'
  out['prior_assets'][old]=dict(result_count=j(root/'ALL_EXPERIMENT_RESULTS.json')['n_results'],statistics_rows=sum(1 for x in csv.DictReader((root/'STATISTICAL_RESULTS.csv').open(encoding='utf-8-sig'))))
 out['v1_fix']={}
 for f,it in j(v1/'SERVER_FIX_RECORDS.json')['files'].items():
  out['v1_fix'][f]={a:sha((d/dir/'research/uarcap_next_method'/f).read_bytes())==it[a+'_sha256'] for a,dir in [('before','v1dev'),('after','fix1')] if a+'_sha256' in it and it[a+'_sha256']}
 return out
def splits():
 z=j(v1/'stage0/SOURCE_SPLIT_MANIFEST.json')
 assert sha(json.dumps({k:z[k] for k in ('splits_clusters','splits_videos','seed')},ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())==z['manifest_sha256']==j(v1/'task_receipts/stage0_cpu.json')['manifest_sha256']
 groups=z['splits_clusters'];vids=z['splits_videos'];c=z['video_to_cluster']
 for k,g in groups.items():
  assert set(g)=={c[i] for i in vids[k]} and len(set(g))==len(g) and len(set(vids[k]))==len(vids[k])
 for a,b in itertools.combinations(groups,2):
  assert not set(groups[a])&set(groups[b]) and not set(vids[a])&set(vids[b])
 with zipfile.ZipFile(d/'public14.zip') as x:raw=x.read('test_videodatainfo.json')
 assert sha(raw)=='1d09999f3d32311063889e8a5f351988a116d58b9dc3c1ed5a5ce90a4ff8d95d'
 test={'CLUSTER::YT::'+v['url'].split('v=')[-1].split('&')[0] for v in json.loads(raw)['videos']}
 out={'sets':{k:dict(groups=len(a),videos=len(vids[k]),overlap_test_sources=len(test&set(a))) for k,a in groups.items()},'disjoint_pairs':10,'all_7010_overlap_test_sources':len(test&set(c.values()))}
 ids=sorted(groups['train_512'])+sorted(groups['reserve_train_pool'])
 train=set(vids['train_512']+vids['reserve_train_pool'])
 banks={n:sorted(i for i in train if c[i] in a) for n,a in [(k,set(ids[:k])) for k in (512,1024,2048,3972)]}
 def pairs(b):return [(b[i],b[i+1]) for i in range(256)]
 out['tiers']={}
 for n,b in banks.items():
  p=pairs(b)
  out['tiers'][n]=dict(n=len(b),n_sources=len(set(map(c.get,b))),triplet_anchors_sources=len({c[x] for x,y in p}),adjacent_same_source=sum(c[x]==c[y] for x,y in p))
 out['identical_training_pairs_n1']=len(set(pairs(banks[1024]))&set(pairs(banks[2048])))
 a=banks[2048][:int(256*1.35)]
 out['n2']=dict(videos=len(a),sources=len(set(map(c.get,a))),from_initial_train=len(set(a)&set(banks[512])),same_source_counterfactual=sum(c[v]==c[a[(i+len(a)//2)%len(a)]] for i,v in enumerate(a)))
 out['triplets_from_original_512']={k:sum(i in set(banks[512]) for i in b[:256]) for k,b in banks.items()}
 shuffle=random.Random(42);perm=list(range(1394));shuffle.shuffle(perm)
 p=[i if i!=j else (j+1)%1394 for j,i in enumerate(perm)]
 out['hard_control']=dict(fixed_before=sum(i==j for i,j in enumerate(perm)),distinct_full=len(set(p)),distinct_1200=len(set(p[:1200])),unchanged_set_overlap=len(set(p[:1200])&set(range(1200))))
 return out
def effects():
 rows=[]
 for k in ('u1','u2','u3'):
  q=rec(k);x=q['summaries'];y=x['oof_calibration'];n=q['n_train_videos'];m=q['n_unique_generations']
  assert m==y['n_oof_samples']==x['plain_utility_mlp']['n_train_samples']
  rows.append(dict(tier=k,groups=y['n_unique_source_clusters'],videos=n,rows=m,nonkeep=m-n,keep_pct=round(100*n/m,4),pairs=x['pairwise_ranking_utility']['n_pairs'],MAE=y['mean_abs_residual'],absolute_residual_sum=round(m*y['mean_abs_residual'],5),constant_sum_MAE=round(3150*4.92373226/m,6),q75=y['quantile_margin'],huber_sum=round(m*x['plain_utility_mlp']['final_loss'],5)))
 table('UTILITY_DENOMINATORS.csv',rows)
 arms=[]
 for k,field,base in [('a1','arm_cider_x100','default_caption'),('c1','cider_by_control','unadapted_frozen'),('n1d_temporal_probe','cider_by_arm','global_mean_pool'),('n1d_temporal_learn','cider_by_arm','global_mean_pool'),('n2','cider_by_arm','frozen_no_retrieval'),('n3','n3_ciders_x100','plain_caption_ft')]:
  q=rec(k);y=q[field];scores={a:t['mean_cand'] if isinstance(t,dict) else t for a,t in y.items()}
  for a,t in scores.items():
   p=y[a] if isinstance(y[a],dict) else {}
   if p:assert abs(p['paired_delta']-(t-scores[base]))<2e-6
   arms.append(dict(task=q['task_id'],arm=a,score=t,baseline=base,delta=round(t-scores[base],6),lo=p.get('ci95_low'),hi=p.get('ci95_high'),p=p.get('bootstrap_p_two_sided')))
 table('ARM_DELTAS.csv',arms)
 return rows
def prior():
 base=l/'public_artifacts';b=j(base/'index.json')['entries'];a=j(d/'live14/research/uarcap_v3_live_status/public_artifacts/index.json')['entries']
 res=[];identical=0
 for k,q in b.items():
  for f in ('receipt','metrics_xz','prediction_xz'):
   assert sha((base/q[f]).read_bytes())==q[f+'_sha256']
  if k in a:
   assert all(q[z+'_sha256']==a[k][z+'_sha256'] for z in ('receipt','metrics_xz','prediction_xz'))
   identical+=1
  y=json.loads(lzma.decompress((base/q['metrics_xz']).read_bytes()))
  row=dict(task=k,index_split=q['split'],n=q['n_rows'],same_as_1214=int(k in a))
  for split in ['test2990','test2690','dev300','test670']:
   val=y['splits'].get(split);row[split]=val['CIDEr_x100'] if val else ''
   if val and split!='test670':
    vals=val['per_sample_cider'];assert len(vals)==val['n_queries']
    assert abs(sum(vals.values())*100/len(vals)-val['CIDEr_x100'])<.00011
  res.append(row)
 table('V3_TERMINAL_METRICS.csv',res)
 return {'index':len(b),'identical':identical,'P7_label_discrepancy':sum(bool(x['test670']) and x['index_split']=='test2990' for x in res)}
if __name__=='__main__':
 result=dict(checks=checks(),sources=splits(),utility=effects(),v3=prior())
 save('AUDIT_NUMBERS.json',result)
 print(json.dumps(result,ensure_ascii=False,indent=2))
