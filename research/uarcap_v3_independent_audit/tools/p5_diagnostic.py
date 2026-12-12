"""Test histogram mass for the actual P5 fixed budget policy, CPU only."""
from recheck import *
s=P(sys.argv[1])/'research/uarcap_query_guided_selection/src'
sys.path.insert(0,str(s.resolve()))
from uarcap_qfes.adaptive_budget import build_adaptive_ext_payload
from uarcap_qfes.qfes_filter import PromptTokenBudgetCounter,default_token_count
counter=PromptTokenBudgetCounter(encode_len_fn=default_token_count,tokenizer_provenance='local_cpu_regex_test_only')
x=['a dog is running']*7
rows=[]
for k in range(1,8):
 t=counter.count_full_prompt_tokens(x[:k])
 o,v=build_adaptive_ext_payload(['v'],{'v':[x,[1]*7]},'fixed_mean_token_matched_ctrl',{'frozen_mean_target_prompt_tokens':t},prompt_counter=counter)
 rows.append(dict(expected=k,actual=len(o['v'][0]),recorded=sum(v['k_distribution'].values()),n=v['n_queries']))
save('P5_HISTOGRAM_CHECK.json',rows)
print(rows)
