import json,os,hashlib,datetime,pathlib
RT='/home/bn/uarcap_v3_runtime'; BASE='/home/bn/uarcap_original_baseline_runtime'
PKG='/home/bn/UARCap_v3_repo/research/uarcap_query_guided_selection'
split=[l.strip() for l in open('/home/bn/UARCap_v3_repo/manifests/msrvtt_test2990.tsv') if l.strip()]
dag={t['task_id']:t for t in json.load(open(os.path.join(PKG,'TASK_DAG.json')))['tasks']}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<20),b''): h.update(c)
    return h.hexdigest()
out={'schema':'uarcap_v3.new_prediction_reuse_audit.v1','generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'frozen_split_size':len(split),'entries':[],'notes':[
  'Frozen REUSED_BASELINE_TASK_MAP covers only msrvtt_orig and videoufo_full; smaller-scale predictions are audited here but are not auto-skipped without exact V3 retrieval-asset SHA equivalence and explicit frozen-map support.']}
for scale in ['10k','50k','100k','250k','500k']:
    d=os.path.join(BASE,f'textonly_{scale}_top7'); pred=os.path.join(d,'generated_captions.json'); met=os.path.join(d,'METRICS.json')
    if not os.path.exists(pred): out['entries'].append({'database':f'videoufo_{scale}','status':'MISSING'}); continue
    rows=json.load(open(pred)); ids=[r.get('image_name') for r in rows]
    tid=f'p0__videoufo_{scale}__original__k7'
    cfg=dag.get(tid,{}).get('config',{})
    e={'database':f'videoufo_{scale}','k':7,'ranking':'original','task_id':tid,
       'task_in_dag':tid in dag,'task_config_matches':cfg.get('database')==f'videoufo_{scale}' and str(cfg.get('k'))=='7' and cfg.get('ranking')=='original',
       'prediction_path':pred,'n_rows':len(rows),'n_unique_ids':len(set(ids)),
       'ids_match_test2990':set(ids)==set(split),'sha256':sha(pred),
       'metrics':json.load(open(met)) if os.path.exists(met) else None,
       'frozen_reuse_map_status':'NOT_PRESENT_FOR_SMALL_SCALES',
       'auto_skip_authorized':False,
       'reason_if_not':'Requires exact V3 chain_a retrieval-asset SHA equality and frozen reuse-map entry; server does not modify frozen reuse constants.'}
    out['entries'].append(e)
json.dump(out,open(os.path.join(RT,'preflight','NEW_PREDICTION_REUSE_AUDIT.json'),'w'),indent=2)
print(json.dumps({'entries':[(e.get('database'),e.get('status'),e.get('ids_match_test2990')) for e in out['entries']]},indent=2))
