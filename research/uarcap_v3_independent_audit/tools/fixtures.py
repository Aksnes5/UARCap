"""Use after get.py and more.py in a clean partial clone. Source data only."""
from get import get
fixtures = (r'^research/uarcap_query_guided_selection/|^manifests/|^dev300_queries.txt$|'
            r'^research/original_paper_faithful_baseline/(MANIFEST.json|results/textonly|scripts/eval_textonly|.*10k_top20)|'
            r'^evcap_external/(outputs/eval_msvd_D3/|models/(Qformer|evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5)\.py)|'
            r'^scripts/make_.*retrieval.*\.py$')
for snapshot, sha in [('base','29ec97d'),('ready','028e8bc'),('server','1df47f0'),('fix','ac3bd52'),('cand','4b564d0')]:
    get(snapshot,sha,fixtures+(r'|^research/uarcap_v3_offline_tools/' if snapshot=='cand' else ''))
get('next','03d2986',r'^research/uarcap_v3_live_status/retrieval_case_analysis/ALL_CASES.json$')
get('hist','9e5dc07',r'uarcap_q2/common/gpu_lock.py$')
get('pre','128c4ed',r'^research/uarcap_v3_stage1_preflight/.*(json|md)$')
