"""Test delivery in a temporary local Git repository with no remote configured."""
import sys, subprocess, tempfile, json, os
from pathlib import Path as P
sys.path.insert(0,str(P(sys.argv[1]).resolve()/'research/uarcap_query_guided_selection/src'))
from uarcap_qfes import milestone_delivery as m
from uarcap_qfes.qfes_filter import apply_qfes_method_to_query,decompose_caption_rule_based
from uarcap_qfes.watchdog_recovery import verify_fixed_code
with tempfile.TemporaryDirectory() as tmp:
    repo=P(tmp)/'isolated'
    repo.mkdir()
    os.environ['GIT_ALLOW_PROTOCOL']='file'
    def git(*a):
        return subprocess.check_output(['git','-C',str(repo),*a]).decode().strip()
    git('init','-q')
    git('config','user.name','Local audit fixture')
    git('config','user.email','audit@example.invalid')
    git('config','commit.gpgsign','false')
    git('config','core.hooksPath',str(P(tmp)/'no-hooks'))
    assert not git('remote')
    (repo/'unrelated.txt').write_text('control')
    git('add','unrelated.txt')
    (repo/'stage').mkdir()
    (repo/'stage'/'metric.json').write_text('{}')
    result=m.attempt_resilient_git_push(repo,'local-audit-fixture','M4','stage',P(tmp)/'queue.json',max_retries=1)
    paths=git('ls-tree','--name-only','-r','HEAD').splitlines()
    c=['the light is on']
    res=apply_qfes_method_to_query('q',c,c,'f3_consensus_only',.2,.65,1,2,decompose_caption_rule_based)
    data=dict(push=result['status'],queue_written=(P(tmp)/'queue.json').exists(),committed=paths,
              rendered=res['filtered_captions'],removable=res['n_legal_removable_spans'],
              code={P(d).name:verify_fixed_code(d)['reason'] for d in sys.argv[1:]})
    print(data)
    (P(__file__).resolve().parents[1]/'DELIVERY_CHECK.json').write_text(json.dumps(data,indent=2)+'\n',newline='\n')
