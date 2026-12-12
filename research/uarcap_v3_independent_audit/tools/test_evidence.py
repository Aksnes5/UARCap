"""Record actual local pytest log summaries and hashes. Does not execute or modify tests."""
from recheck import *
d=P(sys.argv[1])
tests={}
for key,h in [('base.full','29ec97d'),('ready.full','028e8bc'),('tool.all','f546e0b'),('next.all','03d2986'),('server.final','1df47f0'),('fix.final','ac3bd52'),('cand','4b564d0'),('ready.torch2','028e8bc'),('fix.torch2','ac3bd52'),('cand.torch2','4b564d0')]:
    b=(d/(key+'.log')).read_bytes()
    lines=b.decode('utf8').splitlines()
    tests[key]=dict(commit=h,log_sha256=sha(b),summary=lines[-1],failure_names=[x.strip('_ ') for x in lines if x.startswith('___')],skips=[re.sub(r'at /media/.*','at XCLIP_DIR',x) for x in lines if x.startswith('SKIPPED')])
cases=read(out/'COUNTEREXAMPLES.json')
extra=read(out/'TORCH_CPU_CHECK.json')
save('INDEPENDENT_TEST_RESULTS.json',dict(
    environment='Windows Python 3.11.9 numpy 2.3.5 pytest 9.1.1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 -B -p no:cacheprovider CPU only',
    production_changed=False,gpu_runs=0,pytest=tests,
    early_attempts=['Partial fixture trees and import/path issues resolved before signed runs','Before Torch finished staging and UARCAP_V3_REPO was set, collection failed. torch2 is the complete second environment.'],
    latest_three_no_torch=dict(passed=70,failed=0,skipped=3),
    additional_torch=extra,interpreter_preflight='No local frozen clip/clip.py or server checkpoint. With CPU Torch the module-level skip expands to 17 cases.',
    adversarial=dict(counts=Counter(x['status'] for x in cases),details='COUNTEREXAMPLES.json',expected_exit=1,not_independent_bug_count=True),
    isolated_git=read(out/'DELIVERY_CHECK.json'),
    other_checks=['TOOLKIT_REPLAY.json','ASSET_EVIDENCE.json','CASE_CHECK.json','RAW_CIDER_CHECK.csv','RUN_CROSSCHECK.csv','CHAIN_OVERLAP.json']))
