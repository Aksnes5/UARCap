import tempfile,json
from export_minimal import P,digest,extract,fp
def put(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    b=json.dumps(obj).encode()
    p.write_bytes(b)
    return digest(b)
with tempfile.TemporaryDirectory() as tmp:
    root=P(tmp);r=root/'runs';a=root/'assets'
    ids=['private_query_1','private_query_2']
    def row(k):return {i:[['private_text']*k,[1]*k,[['a']]*k] for i in ids}
    index={'p0__videoufo_full__original__k7':dict(ext_sha256=put(a/'reranked/chain_a_full_original.json',row(7)))}
    for k in (5,7):
        for m in ('f4_visual_only','f5_qfes_joint'):
            f=f'videoufo_full__{m}__k{k}'
            z=row(k)
            if k==5 and m.startswith('f5'):z[ids[0]][0][0]='second'
            index['p2__'+f]={'ext_sha256':put(a/'qfes'/(f+'.json'),z)}
    t='p2__'+f
    pred=[dict(image_name=i,prediction='hidden_prediction',captions=['private_gt']) for i in ids]
    put(r/t/'RUN_RECEIPT.json',dict(**index[t],prediction_sha256=put(r/t/'generated_captions.json',pred)))
    grid=r/'dev300_qfes_grid'
    gate=grid/'f5_dr20_a65'
    put(gate/'RUN_RECEIPT.json',dict(ext_sha256=put(grid/'f5_dr20_a65_ext.json',{ids[0]:row(7)[ids[0]]}),prediction_sha256=put(gate/'generated_captions.json',pred[:1])))
    links=dict(receipt_index=fp(index),full_ids=fp(ids),dev_ids=fp(ids[:1]),formal_prediction=digest((r/t/'generated_captions.json').read_bytes()))
    z=extract(root,index,lambda c:3+len(c)*6,2,1,bindings=links)
    assert z['by_k']['5']['rows'][0]['token_delta_f5_minus_f4']==0
    for key in links:
        try:extract(root,index,None,2,1,bindings={**links,key:'bad'})
        except ValueError:pass
        else:raise AssertionError('bad anchor accepted: '+key)
    assert z['by_k']['5']['same']==1 and z['by_k']['7']['same']==2 and z['gate']['same_prediction']==1
    assert 'private_' not in json.dumps(z) and 'hidden_prediction' not in json.dumps(z)
    put(a/'qfes'/(f+'.json'),{})
    try:extract(root,index,None,2,1,bindings=links)
    except ValueError as e:assert 'SHA' in str(e)
    else:raise AssertionError('bad SHA accepted')
    print('PASS: small synthetic evidence, token arithmetic, gate join, no caption leakage, tampered SHA rejected')
