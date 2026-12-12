"""Construct each P9 CLI from the actual clean source, without running subprocesses."""
from recheck import *
d=P(sys.argv[1]).resolve()
q=d/'ready/research/uarcap_query_guided_selection'
sys.path.insert(0,str(q/'src'))
from uarcap_qfes.eval_adapter import build_vidhalluc_runner_command
tasks=read(q/'TASK_DAG.json')['tasks']
a={}
for row in tasks:
 if row['task_type']!='eval_vidhalluc':continue
 c=row['config'];m=c['model_key'];arm=c['evidence_arm']
 stem='qwen' if 'qwen' in m else 'mistral'
 runner=next((d/'hist').rglob(f'run_vidhalluc_mcq_{stem}_clean.py'))
 cmd,_=build_vidhalluc_runner_command('python',runner,m,P('MODEL'),P('MANIFEST'),arm,P('OUT'),P('PRED'))
 cond=cmd[cmd.index('--conditions')+1].split(',')
 a[row['task_id']]=dict(expected_conditions=c['n_conditions'],dag_sample_count=row['n_eval_samples'],
                        emitted_conditions=cond,rows_if_all_600=600*len(cond),model=cmd[cmd.index('--model-id')+1],
                        runner=runner.name,runner_sha256=sha(runner.read_bytes()))
save('P9_CONDITIONS.json',a)
print(len(a),next(iter(a.values())))
