"""Independent CPU integration checks. Inputs: directory with ready/, hist/ and optional real_asset_verification directory."""
from recheck import *
import tempfile
d=P(sys.argv[1]).resolve();r=d/'ready/research';h=d/'hist/research';x=h/'uarcap_q2_experiments/v3_clean/scripts'
sys.path[:0]=list(map(str,[r,r/'uarcap_query_guided_selection/src',x]))
from uarcap_v3_offline_tools.p9_vidhalluc.recover_shared600 import recover_shared600_assets,export_p9_arms_to_v3_clean_jsonl,cross_check_against_official_ach_mcq
from uarcap_v3_offline_tools.p7_msvd.msvd_readiness import build_msvd_split_manifest_from_historical_preds
from uarcap_qfes.eval_adapter import build_query_key_index,resolve_query_key_index,score_vidhalluc_predictions
from uarcap_qfes.fusion_and_cross_dataset import build_p9_vidhalluc_qfes_manifest
from audit_vidhalluc_leakage_gate import audit_manifest
def lines(p):return [json.loads(l) for l in p.read_bytes().splitlines() if l]
f=next(h.rglob('EREAL_DIRECTION_D_600_MANIFEST.jsonl'))
rows=lines(f);lookup={t['item_id']:t for t in rows}
a={'source_sha256':sha(f.read_bytes()),'questions':len(lookup),'clips':len({i['query_clip'] for i in rows}),'sources':len({i['source_id'] for i in rows})}
assert len(lookup)==len(rows)==600 and a['source_sha256']=='f9bb0a7b0a97e512fbdbe7f6c328a4477a939aff25f93b060222ac943c3ea720'
for t in rows:
 o=t['option_order_original_letters'];assert sorted(o)==list('ABCD')
 assert t['presented_choices']=={k:t['choices_original'][i] for k,i in zip('ABCD',o)}
 assert o['ABCD'.index(t['correct_presented_letter'])]==t['correct_answer_original_letter']
a['presentation_remapped']=sum(t['correct_presented_letter']!=t['correct_answer_original_letter'] for t in rows)
ms=next((d/'ready/evcap_external/outputs/eval_msvd_D3').glob('*captions.json'))
with tempfile.TemporaryDirectory() as tmp:
 b=P(tmp);recover_shared600_assets(f,b)
 a['P7']=build_msvd_split_manifest_from_historical_preds(ms,b)
 ids=(b/'msvd_test670_stems.txt').read_text().splitlines()
 src={i.rsplit('_',2)[0] for i in ids}
 a['P7'].update(sources=len(src),empty_refs=sum(not v for v in read(b/'msvd_test670_gt_refs.json').values()),D3_hash=sha(ms.read_bytes()))
 fp=d/'ready/manifests/clips_full.tsv'
 with fp.open(encoding='utf8') as fh:a['P7']['manifest_source_overlap']=len(src&{z.split('\t')[0].rsplit('.',1)[0] for z in fh})
 if len(sys.argv)>2:
  local=P(sys.argv[2]);a['windows_bytes_equal']={p.name:p.read_bytes()==(b/p.name).read_bytes() for p in local.rglob('*') if p.is_file() and (b/p.name).exists()}
  a['windows_bytes_equal'].update(msvd_d3_real=ms.read_bytes()==(local/'msvd_d3_real.json').read_bytes(),frozen600=f.read_bytes()==(local/f.name).read_bytes())
 key=(b/'shared600_clip_ids.txt').read_text().splitlines();idx=build_query_key_index(key)
 base=read(b/'track_b_shared600_manifest.json');gt=b/'ach_mcq_shared600.json'
 a['lookup_hits']={k:sum(resolve_query_key_index(t[k],*idx)!=None for t in base['items']) for k in ['question_id','query_clip']}
 a['committed_ids']={name:(b/name).read_text()==next((r/'uarcap_v3_offline_tools').rglob(name)).read_text() for name in ['shared600_clip_ids.txt','msvd_test670_stems.txt']}
 a['bad_bg6']=sum(len(i['real_bg6'])!=6 for i in base['items'])
 for p in h.rglob('*predictions.jsonl'):
  pred=lines(p);c=Counter();seen=set();bad=0;invalid=0;correct=Counter()
  for t in pred:
   uid=t['item_id'];v=lookup[uid];k=t['condition'];c[k]+=1;seen.add((uid,k))
   bad+=any(v[z]!=t[z] for z in ['query_clip','question','presented_choices','correct_presented_letter'])
   invalid+=t['parsed_letter'] not in list('ABCD')
   correct[k]+=int(t['parsed_letter']==v['correct_presented_letter'])
  scored=score_vidhalluc_predictions(p,gt)
  a[str(p.relative_to(h)).replace('\\','/')]={'models':list({z['model_id'] for z in pred}),'conditions':c,'correct_recomputed':correct,'invalid':invalid,'duplicates':len(pred)-len(seen),'identity_mismatches':bad,'same_counts_as_WPA':all(scored['by_condition'][k]['n_correct']==n for k,n in correct.items()),'manifest_sha':list({z['manifest_file_sha256'] for z in pred}),'frames_example':str(pred[0]['frame_meta'])[:140]}
 # Schema simulation only. Use unmodified BG6 to isolate transport from selection.
 pm=b/'candidate.json';clean=b/'converted.jsonl'
 build_p9_vidhalluc_qfes_manifest(base,lambda q,c,arm:c,arms=['f2a_random_span'],out_path=pm)
 export_p9_arms_to_v3_clean_jsonl(pm,f,clean)
 for tag,path,gtpath in [('original',f,None),('worker_json',pm,gt),('export_with_recovered_gt',clean,gt),('export_no_official_gt',clean,None)]:
  try:
   result=audit_manifest(path,gtpath)
   a[tag]=[result['gate_status'],str(result.get('failures'))[:200],str(result.get('checks',{}).get('C5_matches_ach_mcq_verbatim'))]
  except Exception as e:a[tag]=type(e).__name__+' '+str(e)[:100]
 one=read(gt)['items'][0]
 (b/'one').write_text(json.dumps({'items':[one]}))
 (b/'changed').write_text(json.dumps({one['query_clip']:{'Question':one['question'],'Correct Answer':one['correct_answer_original_letter'],'choices':{'A':'altered'}}}))
 a['false_verbatim_pass']=cross_check_against_official_ach_mcq(b/'one',b/'changed')['passed']
save('ASSET_EVIDENCE.json',a)
print({k:v for k,v in a.items() if '/' not in k})
