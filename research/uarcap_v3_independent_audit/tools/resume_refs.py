"""Record the change in the remotely published lineage through a fixed non-circular anchor."""
from recheck import *
import subprocess
def git(*args):
    return subprocess.check_output(['git',*args]).decode().strip()
old=read(out/'DEPLOYMENT_VERSION_MATRIX.json')['refs']
prior=read(out/'ALL_REFS_GRAPH.json')['commit_parents']
resume=read(out/'AUDIT_RESUME_LEDGER.json')
snap=read(out/'LATEST_SERVER_SNAPSHOT.json')
anchor=git('rev-parse','945c57e')
refs={r.split()[1].removeprefix('origin/'):r.split()[0] for r in git('for-each-ref','--format=%(objectname) %(refname:short)','refs/remotes/origin').splitlines()}
assert refs[resume['fix_branch']]==resume['candidate_local_and_remote']
git('merge-base','--is-ancestor',anchor,refs[resume['audit_branch']])
git('merge-base','--is-ancestor',snap['sha'],refs[snap['branch']])
refs[resume['audit_branch']]=anchor;refs[snap['branch']]=snap['sha']
graph={}
for line in git('log','--format=%H %P',*refs.values()).splitlines():
    k,*v=line.split();graph[k]=v
diff={k:[old.get(k),refs.get(k)] for k in sorted(set(old)|set(refs)) if old.get(k)!=refs.get(k)}
added={h:v for h,v in graph.items() if h not in prior}
assert prior.items()<=graph.items()
assert all(p in prior or p in added for v in added.values() for p in v)
source='research/uarcap_query_guided_selection'
auto='research/uarcap_v3_live_status/automation'
paths=git('diff','--name-only',resume['prior_snapshot'],snap['sha'],'--',source,auto).splitlines()
save('RESUME_REFS_DELTA.json',dict(anchor=anchor,scope='origin tracks up to anchor. Subsequent audit-only commits excluded to avoid self-reference.',count=len(refs),commits=len(graph),new_parents=added,ref_changes=diff,live_source_or_automation_changes=paths))
print(len(refs),len(graph),len(added),diff,paths)
