"""Selected real cases and lexical proxies. No factuality labels. Runs on CPU only."""
from recheck import *
import itertools
d=P(sys.argv[1]);root=d/'ready';live=d/'live/research/uarcap_v3_live_status';c=live/'retrieval_case_analysis';h=d/'hist'
sys.path.insert(0,str(root/'research/uarcap_query_guided_selection/src'))
from uarcap_qfes import reranking as rank,qfes_filter as q
from PIL import Image
cases=read(c/'ALL_CASES.json')['cases'];frames=h/'research/uarcap_v3_live_status/retrieval_case_analysis'
tests={}
for line in (c/'SHA256SUMS.txt').read_text().splitlines():
 digest,name=line.split(None,1);path=c/name if (c/name).is_file() else frames/name
 tests[name]=path.is_file() and sha(path.read_bytes())==digest
imgs=list(frames.rglob('*.jpg'))
for p in imgs:
 with Image.open(p) as im:im.verify()
a=live/'public_artifacts';pred={};metrics={};rec={}
for t,e in read(a/'index.json')['entries'].items():
 if not t.startswith(('p0__','p1__')):continue
 rec[t]=read(a/e['receipt'])
 if not t.startswith(('p0__videoufo_full','p0__msrvtt_orig')):continue
 pred[t]={v['image_name']:v for v in json.loads(lzma.decompress((a/e['prediction_xz']).read_bytes()))}
 metrics[t]=json.loads(lzma.decompress((a/e['metrics_xz']).read_bytes()))['splits']['test2690']['per_sample_cider']
o=dict(jpg=len(imgs),checked=len(tests),failed=[n for n,v in tests.items() if not v],n_cases=len(cases),representatives=sum(v['is_representative'] for v in cases),per_config={},representative_observations={},method_scope='D/CF replay from selected raw candidates only')
for db,m in itertools.product([M,F],['original','d','cf']):
 rs=[rec[task(db,k,m)] for k in (1,3,5,7)]
 assert len({v['ext_sha256'] for v in rs})==1
 assert [v['k'] for v in rs]==[1,3,5,7]
 o['per_config'][db+'_'+m]=[rs[0]['ext_sha256'],len(rs)]
o['between_db']={}
for k in [1,3,5,7]:
 u=task(F,k);v=task(M,k);keys=sorted(metrics[u])
 diff=np.array([100*(metrics[u][i]-metrics[v][i]) for i in keys])
 o['between_db'][k]=dict(**boot(diff),same_text=sum(pred[u][i]['prediction']==pred[v][i]['prediction'] for i in keys))
o['dev_in_selected']=sum(z['query_video_image_key'] not in metrics[task(F,7)] for z in cases)
o['scales']={};o['case_errors']=Counter();budget=[];demo=[]
stop=set('a an on to the of is and at it with in are by for was has as that from his her their man woman people person video clip shows showing there'.split())
words=lambda c:set(re.findall('[a-z]+',c.lower()))-stop
def jac(x,y):return len(x&y)/max(1,len(x|y))
def names(v):return {m.lower() for s in v for m in re.findall(r'(?<!^)\b[A-Z][a-z]{2,}\b',s)}
for db,title in [(M,'msrvtt'),(F,'videoufo')]:
 sims=[];evs=[]
 for z in cases:
  i=z['query_video_image_key'];b=z['retrieval'][title];raw=b['raw_top20'];orig=b['reranked_top20']
  sims.extend(float(u['similarity_raw']) for u in raw)
  pool=[u['caption'] for u in raw];rr=[u['caption'] for u in orig]
  o['case_errors']['top20_set']+=int(Counter(pool)!=Counter(rr))
  o['case_errors']['non20']+=int(len(pool)!=20)
  for k in [1,3,5,7]:
   t=task(db,k);suffix=title+'_k'+str(k)
   o['case_errors']['prefix']+=int(b['top_k']['k'+str(k)]!=rr[:k])
   o['case_errors']['prediction']+=int(z['final_generated_captions'][suffix]!=pred[t][i]['prediction'])
   o['case_errors']['cider']+=int(abs(metrics[t][i]-z['sample_cider'][suffix])>.000001)
   o['case_errors']['reference_set']+=int(Counter(z['official_gt_captions'])!=Counter(pred[t][i]['captions']))
  if z['is_representative']:
   o['representative_observations'][z['case_id']]=dict(predictions=z['final_generated_captions'],scores=z['sample_cider'])
  if db==M:o['case_errors']['msr_test_candidate']+=sum(int(path in pred[t]) for u in raw for path in u.get('source_video_paths',[]))
  if db==F:
   src=z['official_video_metadata']['url'].split('v=')[-1]
   o['case_errors']['same_ufo_source']+=sum(any(t.rsplit('.',1)[0]==src for t in u['clip_ids']) for u in raw)
  entries=[dict(caption=e['caption'],score=e['similarity_raw']) for e in raw]
  for mode,ls in [('original',rr),('d_replayed',rank.rank_historical_d_sentence_rouge(entries)[0]),('cf_replayed',rank.rank_cf_raw_xclip(entries)[0])]:
   for fr,to in [(1,3),(3,5),(5,7),(1,7)]:
    a1=ls[:fr];a2=ls[fr:to];A=words(' '.join(a1));B=words(' '.join(a2))
    evs.append((mode,fr,to,jac(A,B),len(B-A),len(names(a2)-names(a1)),sum(i.endswith('ing') for i in B-A),int(not (A&B)),len({w for w in B-A if w in {'president','boy','girl','women','men','player','child','children','baby','woman','man'}})))
  # Explicit sensitivity only. Rule decomposition, regex counts and deterministic text-overlap surrogate, never X-CLIP.
  for k in [5,7]:
   for method in read(root/'research/uarcap_query_guided_selection/configs/qfes_frozen_config.json')['methods']:
    u=q.apply_qfes_method_to_query(i,pool,rr[:k],method,.2,.65,2026120611,2026120629,q.decompose_caption_rule_based,query_text_sim_fn=lambda texts:[jac(words(txt),words(rr[0])) for txt in texts])
    budget.append(dict(db=db,k=k,case=z['case_id'],method=method,target=u['target_prompt_tokens'],actual=u['final_prompt_tokens'],error=u['budget_abs_error_tokens'],legal=u['n_legal_removable_spans'],reduction=u['actual_token_reduction_frac']))
 o['scales'][title]=np.percentile(sims,[0,50,100]).tolist()
 for mode,fr,to in sorted({r[:3] for r in evs}):
  rr=[r[3:] for r in evs if r[:3]==(mode,fr,to)]
  demo.append(dict(db=db,method=mode,k_from=fr,k_to=to,n=len(rr),**dict(zip(['topic_jaccard','new_content','new_capitalized','new_ing','zero_overlap','new_person_terms'],np.round(np.mean(rr,axis=0),5)))))
csvout('EVIDENCE_PROXY_40.csv',demo);csvout('SIMULATED_BUDGET_ONLY.csv',budget)
o['simulated_budget']={}
for method in sorted({z['method'] for z in budget}):
 rows=[z for z in budget if z['method']==method];x=[z['error'] for z in rows]
 o['simulated_budget'][method]=dict(n=len(rows),p50_p95_max=np.percentile(x,[50,95,100]).tolist(),outside3=sum(i>3 for i in x),no_legal=sum(z['legal']==0 for z in rows))
o['historical_full']={}
for k in (1,3,5,7):
 old=read(h/f'research/original_paper_faithful_baseline/results/textonly_full_top{k}/generated_captions.json');p=pred[task(F,k)]
 o['historical_full'][k]=dict(n=len(old),identical=sum(z['prediction']==p[z['image_name']]['prediction'] for z in old),after_strip=sum(z['prediction'].strip()==p[z['image_name']]['prediction'] for z in old))
o['csv_matches_after_crlf']=sha((c/'ALL_CASES.csv').read_bytes().replace(b'\n',b'\r\n'))==(c/'SHA256SUMS.txt').read_text().split()[0]
raw=read(h/'external/external_test_top20.json')
o['old_ufo_exact_order_40']=sum([r['caption'] for r in raw[z['query_video_image_key']]]==[r['caption'] for r in z['retrieval']['videoufo']['raw_top20']] for z in cases)
save('CASE_CHECK.json',o)
print(o['case_errors'],o['failed'][:3],o['between_db'][5],o['historical_full'],o['old_ufo_exact_order_40'],o['simulated_budget'])
