"""Run at repository root after fetching all refs. Only history and tree objects needed."""
from pathlib import Path
import subprocess,json,collections
out=Path(__file__).resolve().parents[1]
def git(*a):return subprocess.check_output(['git',*a]).decode().strip()
def save(p,x):(out/p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
refs={r.split()[1][7:]:r.split()[0] for r in git('for-each-ref','--format=%(objectname) %(refname:short)','refs/remotes/origin').splitlines() if 'independent-cross-audit' not in r}
graph={};time={}
for line in git('log','--format=%H %ct %P',*refs.values()).splitlines():
 h,t,*pars=line.split();graph[h]=pars;time[h]=int(t)
def anc(h):
 seen=set();stack=[h]
 while stack:
  n=stack.pop()
  if n not in seen:seen.add(n);stack.extend(graph[n])
 return seen
frozen=git('rev-parse','29ec97d')
branches={}
for r,h in refs.items():
 a=anc(h)
 roots=sorted(k for k in a if not graph[k])
 parents=[k for k in refs.values() if k!=h and k in a]
 dirs=git('ls-tree','--name-only',h+':research').splitlines() if 'research' in git('ls-tree','--name-only',h).splitlines() else []
 branches[r]=dict(head=h,total_ancestors_including_self=len(a),roots=roots,includes_v3_freeze=frozen in a,closest_ancestor_tips=[p for p in parents if not any(p in anc(v) for v in parents if v!=p)],research_dirs=dirs)
save('ALL_REFS_GRAPH.json',dict(branches=branches,commit_parents=graph))
print(len(refs),len(graph))
q='research/uarcap_query_guided_selection/src/uarcap_qfes'
def tree(h):return {l.split('/')[-1]:l.split()[2] for l in git('ls-tree','-r',h,q).splitlines()}
keys='29ec97d 024efb0 dde3682 ac3bd52 1ad93c1 a65ed68 1df47f0 23dcaa6 be3caf9 10d403c 028e8bc f546e0b 03d2986 910de35 3459aa7 6608941 128c4ed'.split()
m={git('rev-parse',k):dict(src_blobs=tree(k),changes_vs_frozen=[p for p,v in tree(k).items() if tree('29ec97d').get(p)!=v]) for k in keys}
for h,v in m.items():print(h[:7],','.join(v['changes_vs_frozen']))
save('DEPLOYMENT_VERSION_MATRIX.json',dict(refs=refs,versions=m,windows_tracked_clean={'wt_next':git('rev-parse','03d2986'),'wt_readiness':git('rev-parse','028e8bc'),'wt_analysis':git('rev-parse','f546e0b')},server={'source':'128c4ed research/uarcap_v3_live_status/WORKER_RECOVERY_RECEIPT.json:14-20,67-74 and SERVER_RUNTIME_STATUS.json','prior_head':'024efb0','worker_pid':2210664,'adapter_sha256_reported':'7dbc4786af3e1a80eac56a2d51815084dfaa32db34cd2ef52b415b2dbbf6dde7','tokenizer':'ac3bd52 reported at restart','M4':'1df47f0 not loaded per receipt','watchdog':'recovery reported, process code not attested','WP_A_and_tools':'no deployment evidence','current_disk_and_process':'UNVERIFIED_SERVER_DEPENDENT'}))
