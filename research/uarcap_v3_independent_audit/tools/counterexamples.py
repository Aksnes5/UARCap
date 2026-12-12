"""Run against clean extracted readiness root. Exit non-zero on unmet scientific safeguards."""
from recheck import *
import tempfile,os,random,contextlib
from unittest.mock import patch
root=P(sys.argv[1]).resolve()
sys.path[:0]=[str(root/'research'),str(root/'research/uarcap_query_guided_selection/src')]
from uarcap_qfes import eval_adapter as ev,qfes_filter as q,analysis_pipeline as ap,watchdog_recovery as wd,sp02_shard_determinism as rng
from uarcap_qfes.asset_reuse import validate_prediction_file
from uarcap_qfes.stats_analysis import pool_random_seeds_per_query,holm_bonferroni
from uarcap_qfes.adaptive_budget import select_k_a1_query_relevance
from uarcap_qfes.fusion_and_cross_dataset import validate_msvd_authentic_config
from uarcap_v3_offline_tools.p9_vidhalluc.extract_vidhalluc_xclip_features import verify_xclip_feature_bundle
res=[]
def check(name,want,value):
 res.append(dict(test=name,expected=want,observed=value,status='PASS' if want==value else 'FAIL'))
def dump(p,data):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data),encoding='utf8');return p
def tok(texts,context_length=77,cut=False):
 ans=np.zeros((len(texts),context_length),np.int32)
 for i,s in enumerate(texts):
  seq=[98]+[ord(w)%50+1 for w in s]+[99]
  if len(seq)>context_length and not cut:raise RuntimeError('too long')
  ans[i,:len(seq)]=seq[:context_length]
 return ans
fix=ev.make_clip_tokenize_compat(tok)
try:tok(['a'],truncate=True);caught=False
except TypeError:caught=True
check('original TypeError',True,caught)
for n in [2,7,77]:
 words=['','x'*(n-2),'x'*(n-1),'中'*(n+30)]
 r=fix(words,context_length=n,truncate=True)
 check(f'BOS EOS pad mixed batch {n}',True,all(z[0]==98 and z[min(len(w)+1,n-1)]==99 and max(z)==99 and np.all(z[len(w)+2:]==0) for w,z in zip(words,r)))
 check(f'batch singleton equivalence {n}',True,all(np.array_equal(z,fix(w,n,True)[0]) for w,z in zip(words,r)))
check('native short equality',True,np.array_equal(tok(['abc']),fix(['abc'],truncate=True)))
try:fix('x'*100,77,False);caught=False
except RuntimeError:caught=True
check('strict no truncation',True,caught)
try:fix('a',1,True);caught=False
except (ValueError,RuntimeError):caught=True
check('reject context shorter than 2',True,caught)
def unexpected(texts,context_length=77,cut=False):
 if 'bad' in texts and not cut:raise RuntimeError('non-length failure')
 return tok(texts,context_length,cut)
try:ev.make_clip_tokenize_compat(unexpected)(['bad'],truncate=True);caught=False
except RuntimeError:caught=True
check('propagate unrelated tokenizer failure',True,caught)
check('one row cannot pass SP02',False,ev.run_shard_invariance_check([dict(image_name='q',prediction='p')]*30,[dict(image_name='q',prediction='p')])['passed'])
check('alias rejects foreign dataset',None,ev.resolve_query_key_index('other/v.mp4',*ev.build_query_key_index(['v'])))
check('duplicate literal id rejected',None,ev.resolve_query_key_index('v',*ev.build_query_key_index(['v','v'])))
check('ambiguous stem withheld',None,ev.resolve_query_key_index('v',*ev.build_query_key_index(['a/v.avi','b/v.avi'])))
check('reject fake checkpoint name',False,validate_msvd_authentic_config('wrong_msvd.pt',3,[3])['valid'])
check('reject partial random seed pairing',0,len(pool_random_seeds_per_query({'q':1,'r':1},{'q':2})[0]))
check('holm running max',[.03,.04,.04],[r['adjusted_p_holm'] for r in holm_bonferroni(dict(a=.01,b=.02,c=.021)).values()])
check('A1 equivalent similarity units',select_k_a1_query_relevance([.19]*7),select_k_a1_query_relevance([19.]*7))
rec=dict(query_id='q',final_tokens=50,final_prompt_tokens=72,actual_token_reduction_frac=.2,n_legal_removable_spans=1,visual_calibration_diag={'raw_direct_span_sim_std':0})
check('gate rejects zero variance and missing arms',False,q.evaluate_qfes_four_tier_gates({'f5_qfes_joint':[rec]},allowed_dev300_ids={'q','missing'})['p2_formal_authorized'])
rec2=dict(rec,query_id='u',final_prompt_tokens=12,final_tokens=1)
check('opposite sample errors cannot prove paired budget',False,q.evaluate_qfes_four_tier_gates({'f5_qfes_joint':[rec,rec2],'f2a_random_span_seedA':[dict(rec2,query_id='q'),dict(rec,query_id='u')]})['gate_3_budget_matching_pass'])
caps=['A robotic arm is being controlled by a computer in a laboratory.','A test is happening in a laboratory.']
def run(alpha,method):
 return q.apply_qfes_method_to_query('q',caps,caps,method,.2,alpha,2026120611,2026120629,q.decompose_caption_rule_based,query_text_sim_fn=lambda texts:[float('laboratory' not in s) for s in texts])
check('robotic arm remains',True,'robotic arm' in run(.65,'f5_qfes_joint')['filtered_captions'][0])
check('alpha extremes change evidence on conflicting signals',True,run(1,'f5_qfes_joint')['filtered_captions']!=run(0,'f5_qfes_joint')['filtered_captions'])
check('F2 reproducible',True,run(.65,'f2a_random_span_seedA')==run(.65,'f2a_random_span_seedA'))
def opposition(alpha):
 x=['A boy is playing in snow','A musician is singing in church']
 return q.apply_qfes_method_to_query('q',x+['The dog runs around in snow'],x,'f5_qfes_joint',.15,alpha,1,2,q.decompose_caption_rule_based,query_text_sim_fn=lambda texts:[float('church' in s) for s in texts])['filtered_captions']
check('verified opposed support and vision signals can switch removal',True,opposition(0)!=opposition(1))
from uarcap_qfes.milestone_delivery import audit_delivery_directory_safety
with tempfile.TemporaryDirectory() as td:
 path=P(td)/'fixed_mean_token_matched_ctrl'/'other_token_directory'/'summary.json'
 dump(path,{})
 check('M4 exemption limited to exact component',False,audit_delivery_directory_safety(td)['safe'])
dag=read(root/'research/uarcap_query_guided_selection/TASK_DAG.json')
tasks={t['task_id']:t for t in dag['tasks']}
def closure(t):return set(t['depends_on']).union(*(closure(tasks[i]) for i in t['depends_on']))
for t in tasks.values():
 if 'a3_joint_qfes_adaptive' in t['task_id']:
  pre='prep__p3_cross_scale_qfes_assets' if '100k' in t['task_id'] else 'prep__p2_formal_qfes_assets'
  check('required producer '+t['task_id'],True,pre in closure(t))
check('all eval_2990 request lock by dispatcher criterion',0,sum(t['task_type']=='eval_2990' and not t['est_gpu_hours'] for t in tasks.values()))
with tempfile.TemporaryDirectory() as tmp:
 b=P(tmp);f=b/'pred';gt=dump(b/'gt',{'items':[dict(question_id='q',correct_presented_letter='A')]})
 def score(rows):
  f.write_text('\n'.join(json.dumps(r) for r in rows))
  try:return ev.score_vidhalluc_predictions(f,gt)['overall_accuracy']
  except (ValueError,RuntimeError):return 'REJECTED'
 row=dict(question_id='q',parsed_letter='B',correct_presented_letter='B')
 check('reject contradictory row GT','REJECTED',score([row]))
 check('reject unmatched item with row GT','REJECTED',score([dict(row,question_id='wrong')]))
 check('reject duplicate question condition','REJECTED',score([row,row]))
 check('invalid scored as wrong',0,score([dict(question_id='q',parsed_letter=None)]))
 check('reject null prediction',False,validate_prediction_file(dump(f,[dict(image_name='q',prediction=None)]),{'q'})['valid'])
 mp=dump(b/'metric',dict(prediction_sha256=sha(f.read_bytes()),splits={'test2690':dict(n_queries=1,CIDEr_x100=777,evaluator='fake')}))
 check('reject wrong evaluator missing IDs',False,ev.ensure_verified_split_metrics(f,mp,{},dict(test2690=['q']),lambda *args:{})['splits']['test2690'].get('CIDEr_x100')==777)
 np.save(b/'v.npy',np.full((2,512),1/np.sqrt(512),np.float16));np.save(b/'i.npy',np.zeros((2,16,512),np.float16));(b/'ids').write_text('B\nA\n')
 check('reject reversed ids and empty frame vectors',False,verify_xclip_feature_bundle(b/'v.npy',b/'i.npy',b/'ids',['A','B'])['valid'])
 for k in (1,3,5,7,'a3'):
  t=task(F,k) if k!='a3' else 'p5__videoufo_full__a3_joint_qfes_adaptive'
  dump(b/'runs'/t/'METRICS_SPLITS.json',dict(splits={'test2990':dict(CIDEr_x100=1 if k==3 else 0,per_sample_cider={'q':.1})}))
 with patch.object(ap,'generate_all_available_figures',return_value=[]):
  for repo,tag in [(b,'without legacy'),(root,'with legacy')]:
   st=ap.collect_and_analyze_v3_results(b,dag,repo_root=repo,n_boot=10)['stats_report']['confirmatory_results']
   check('no dev300 must block CONF8 '+tag,None,next(([v['selected_best_fixed_task_id'],v['selection_split_used']] for k,v in st.items() if k.startswith('CONF_8')),None))
 (b/'worker.pid').write_text('123')
 dump(b/'HEARTBEAT.json',dict(epoch=100,pid=456))
 with patch.object(wd,'pid_alive',return_value=True):
  check('reject heartbeat owned by other PID',False,wd.verify_started(b,0,timeout_sec=.002,sleep_fn=lambda _:None)['ok'])
 snap=rng.capture_rng_state(False);v=[random.random(),np.random.rand()];rng.restore_rng_state(snap,False)
 check('python and numpy round trip',True,v==[random.random(),np.random.rand()])
 snap['state_sha256']='bad'
 try:rng.restore_rng_state(snap,False);caught=False
 except ValueError:caught=True
 check('reject state digest mismatch',True,caught)
save('COUNTEREXAMPLES.json',res)
print(Counter(i['status'] for i in res))
print([(i['test'],i['observed']) for i in res if i['status']=='FAIL'])
sys.exit(int(any(i['status']=='FAIL' for i in res)))
