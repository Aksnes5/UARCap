"""Run within an audit checkout. Read-only unless --seal is supplied."""
from pathlib import Path as P
from collections import Counter
import sys, csv, json, hashlib, ast, re, subprocess
p=P(__file__).resolve().parents[1]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def j(f):return json.loads((p/f).read_bytes())
def rows(f):
    with (p/f).open(encoding='utf8',newline='') as h:
        data=list(csv.DictReader(h))
    assert all(None not in r and None not in r.values() for r in data), f
    return data
def git(*args):
    return subprocess.check_output(['git','-C',str(p),*args]).decode().strip()

names=['EXECUTIVE_AUDIT_SUMMARY_ZH.md','SOURCE_LINEAGE_REPORT.md','DEPLOYMENT_VERSION_MATRIX.json','FULL_RESEARCH_AUDIT_REPORT.md','ISSUE_REGISTER.csv','ISSUE_REGISTER.json','FROZEN_PROTOCOL_COMPLIANCE.md','QFES_METHOD_AUDIT.md','QFES_ABLATION_FAIRNESS_REPORT.md','RANDOMNESS_REPRODUCIBILITY_AUDIT.md','STATISTICAL_INFERENCE_AUDIT.md','DATA_LEAKAGE_AUDIT.md','P7_P9_ASSET_AUDIT.md','P8_MECHANISM_AUDIT.md','K_INCREMENT_INFORMATION_DILUTION_REPORT.md','CANDIDATE_METHOD_READINESS_MATRIX.csv','TEST_EFFECTIVENESS_AUDIT.md','INDEPENDENT_TEST_RESULTS.json','WATCHDOG_DEPLOYMENT_AUDIT.md','SERVER_SAFE_DEPLOYMENT_RUNBOOK.md','PRIOR_RESULTS_IMPACT_ASSESSMENT.md','RESEARCH_PRIORITY_RECOMMENDATION.md','REMAINING_GPU_VALIDATION.json','SERVER_AGENT_MINIMAL_PROMPT.txt']
names += ['AUDIT_RESUME_LEDGER.json','LATEST_SERVER_SNAPSHOT.json','QFES_K5_K7_RESULTS.csv',
          'QFES_F4_F5_COMPONENT_AUDIT.md','QFES_BUDGET_INTERACTION_REPORT.md','QFES_DEV_FORMAL_CONSISTENCY_REPORT.md',
          'QFES_LATEST_RESULTS_INTERPRETATION_ZH.md','QFES_INCREMENTAL_STATISTICAL_REPORT.json',
          'REQUIRED_SERVER_EVIDENCE_EXPORT.json','PPT_READY_RESULTS/QFES.xlsx','PPT_READY_RESULTS/RESULTS_WIDE.csv',
          'RESUME_REFS_DELTA.json','CROSS_LIBRARY_K7.json','EXPORT_BINDINGS.json']
manifest='ARTIFACT_MANIFEST.json'
sums='SHA256SUMS.txt'
files={f.relative_to(p).as_posix():f for f in sorted(p.rglob('*')) if f.is_file() and '__pycache__' not in f.parts and f.name not in {manifest,sums}}
assert set(names)<=files.keys(),set(names)-files.keys()
for n,f in files.items():
    assert f.stat().st_size>0
    if n.endswith('.json'): j(n)
    elif n.endswith('.csv'): assert rows(n)
    elif n.endswith('.py'): ast.parse(f.read_text(encoding='utf8'))
    elif n.endswith('.md'):
        for link in re.findall(r'\]\(([^)]+)\)', f.read_text(encoding='utf8')):
            assert (f.parent/link).is_file(),link
    elif n.endswith('.xlsx'):
        from check_charts import workbook
        workbook(f)
    else: assert n.endswith(('.txt','.mjs')) or n=='.gitattributes'
    assert not re.search(rb'-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[a-zA-Z0-9]{32,}|github_pat_[A-Za-z0-9_]{45,}',f.read_bytes())
issues=j('ISSUE_REGISTER.json')
assert issues==rows('ISSUE_REGISTER.csv')
assert len({r['id'] for r in issues})==len(issues)
refs=j('DEPLOYMENT_VERSION_MATRIX.json')['refs']
for r in issues:
    assert all(r.values()) and refs[r['branch']]==r['commit']
    assert all(re.fullmatch(r'\d+(-\d+)?',x) for x in r['lines'].split(','))
    assert git('ls-tree','--full-tree',r['commit'],'--',':(top)'+r['file']),r['id']
assert len(refs)==65 and len(j('ALL_REFS_GRAPH.json')['commit_parents'])==536
assert len(rows('RUN_CROSSCHECK.csv'))==73
snap=j('LATEST_SERVER_SNAPSHOT.json')
table=rows('LATEST_RUN_CROSSCHECK.csv')
assert len(table)==snap['formal_evaluations']==len({r['task'] for r in table})
assert all(r['ordered']=='True' and r['different_refs']=='0' and r['shard']=='False' for r in table)
extra=rows('INCREMENTAL_CIDER_CHECK.csv')
assert max(float(r['max_abs_error']) for r in extra)<1e-7
assert {(r['split'],r['task']) for r in extra}=={(s,t) for t in snap['added_since_128c4ed'] for s in ('test2690','test2990','dev300')}
assert len(extra)==3*(len(table)-73)
for f in ['PPT_READY_RESULTS/chart_data.json','MSR_EXPLORATORY.json','CROSS_LIBRARY_K7.json']:
    assert j(f)['sha']==snap['sha']
assert len(rows('QFES_K5_K7_RESULTS.csv'))==28
assert sum(x['state']=='COMPLETE_VERIFIED' for x in rows('QFES_K5_K7_RESULTS.csv'))==4+snap['p2_complete']
stats=j('QFES_INCREMENTAL_STATISTICAL_REPORT.json')
assert stats['snapshot']==j('SNAPSHOT_a928fb1.json')['sha']
assert len(stats['rows'])==len(rows('QFES_INCREMENTAL_PAIRS.csv'))==246
assert snap['unchanged_since_a928fb1']==77 and snap['new_since_a928fb1']==['p2__msrvtt_orig__f2b_random_span_seedB__k7']
scores=rows('RAW_CIDER_CHECK.csv')
assert len(scores)==219 and max(float(r['max_error']) for r in scores)<1e-7
assert len(j('COUNTEREXAMPLES.json'))==42 and len(j('P9_CONDITIONS.json'))==6
assert sum(j('DAG_CROSSCHECK.json')['states'].values())==249
assert len(rows('P5_EXPLORATORY.csv'))==18
ledger=j('AUDIT_RESUME_LEDGER.json')['resumed_delivery']
assert ledger['latest_research_snapshot']==snap['sha']==j('EXPORT_BINDINGS.json')['snapshot']
assert ledger['coverage']['independent_split_checks']==len(scores)+len(extra)
assert ledger['coverage']['rows']==2990*len(table)
assert len(j('CROSS_LIBRARY_K7.json')['rows'])==ledger['coverage']['new_cross_library_rows']
anchor=j('EXPORT_BINDINGS.json')
assert anchor['receipt_index']==hashlib.sha256(json.dumps(j('QFES_RECEIPT_CHECK.json'),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
ix={(r['database'],r['method'],r['k']):r for r in rows('QFES_K5_K7_RESULTS.csv')}
assert len(ix)==28
for source in j('PPT_READY_RESULTS/chart_data.json')['rows']:
    for k in ('5','7'):
        x=ix[source['database'],source['method'],k]
        for split in ('dev300','test2690','test2990'):
            y=source[split+'_k'+k]
            assert (x[split]=='' and y is None) or (y is not None and abs(float(x[split])-y)<.000051)
for line,entry in zip(rows('QFES_INCREMENTAL_PAIRS.csv'),stats['rows']):
    assert all(line[k]==str(v) for k,v in entry.items())
assert not j('RESUME_REFS_DELTA.json')['live_source_or_automation_changes']
assets=j('ASSET_EVIDENCE.json')
assert sum(sum(r['conditions'].values()) for k,r in assets.items() if k.endswith('.jsonl'))==16800
expected=[dict(path=n,bytes=f.stat().st_size,sha256=sha(f)) for n,f in sorted(files.items())]
if '--seal' in sys.argv:
    obj=dict(scope='UARCap V3 independent audit. Original Git bytes, before any newline conversion.',
             excluded=[manifest,sums],hash_protocol='Manifest enumerates payload. SHA256SUMS includes the manifest and payload. Self digest excluded.',
             source_refs='DEPLOYMENT_VERSION_MATRIX.json',snapshot=refs['bn/uarcap-v3-stage1-preflight-20261206'],
             latest_snapshot=j('LATEST_SERVER_SNAPSHOT.json')['sha'],
             branch='codex/uarcap-v3-independent-cross-audit-20261212',
             candidate=dict(branch='codex/uarcap-v3-audit-fixes-20261212',commit='4b564d0c0e69208db0b3b612dbd5ff87d89d6224',deployed=False),
             issue_severity=Counter(r['severity'] for r in issues),payload_count=len(expected),files=expected)
    (p/manifest).write_bytes((json.dumps(obj,indent=2,ensure_ascii=False)+'\n').encode())
    (p/sums).write_bytes(''.join(f'{sha(f)}  {n}\n' for n,f in sorted({**files,manifest:p/manifest}.items())).encode())
assert j(manifest)['files']==expected
hashes={s[66:]:s[:64] for s in (p/sums).read_text().splitlines()}
assert hashes=={n:sha(f) for n,f in {**files,manifest:p/manifest}.items()}
if '--head' in sys.argv:
    tree={line.split('\t')[1]:line.split()[2] for line in git('ls-tree','-r','HEAD','.').splitlines()}
    assert set(tree)==set(hashes)|{sums}
    for name,h in tree.items():
        b=(p/name).read_bytes()
        assert h==hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest(),name
print('PASS',len(files)+2,'files',len(hashes),'hashes',len(issues),'issue records')
