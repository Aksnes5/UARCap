"""Bind the offline exporter to verified public outputs and the frozen dev and full ID sets."""
from recheck import *
from export_minimal import fp
d=P(sys.argv[1]);r=d.parent/'ready'
ids=(r/'manifests/msrvtt_test2990.tsv').read_text().splitlines()
dev=['datasets/MSRVTT-v2/videos/'+i+'.mp4' for i in (r/'dev300_queries.txt').read_text().splitlines()]
assert len(set(ids))==2990 and len(set(dev))==300 and set(dev)<set(ids)
a=d/'research/uarcap_v3_live_status/public_artifacts'
snap=read(out/'LATEST_SERVER_SNAPSHOT.json')
assert sha((a/'index.json').read_bytes())==snap['source_sha256']['public_artifacts/index.json']
t='p2__videoufo_full__f5_qfes_joint__k7'
e=read(a/'index.json')['entries'][t]
rows=lzma.decompress((a/e['prediction_xz']).read_bytes())
assert sha(rows)==e['source_prediction_sha256']
assert sorted(x['image_name'] for x in json.loads(rows))==sorted(ids)
save('EXPORT_BINDINGS.json',dict(snapshot=snap['sha'],formal_prediction=sha(rows),full_ids=fp(sorted(ids)),dev_ids=fp(sorted(dev)),receipt_index=fp(read(out/'QFES_RECEIPT_CHECK.json'))))
