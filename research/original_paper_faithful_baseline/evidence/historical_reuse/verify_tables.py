#!/usr/bin/env python
"""Verify paper Tables 2/3/4 row-by-row against existing metric JSONs.

CPU only -- no GPU, no model loading. Each paper row is mapped to the eval
artifact produced by the corresponding checkpoint/prompt in EVCapCode.
The EVCap disk is currently mounted read-only, so this script only reads.
Run: /media/.../Display/repro_evcap/venv/bin/python /home/bn/evcap_repro_notes/verify_tables.py
"""
import json
import os

ROOT = '/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/EVCapCode'
Q = 'outputs/old/eval_evcap_msrvtt_quality'
QV = 'outputs/old/eval_evcap_msrvtt_quality_video'
TXT = 'outputs/eval_evcap_msrvtt_quality_text'
MSRVTT = 'outputs/old/eval_evcap_msrvtt'
OUR_FULL = ('outputs/eval_repro_msrvtt/'
            'eval_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_review.json')

T2 = [
    ('(1) Baseline', [86.0, 49.9, 32.2, 66.4, 70.8],
     f'{MSRVTT}/eval_evcap_top7_bs1_no_retriever_prompt0.json'),
    ('(2) + Retrieval', [85.9, 49.0, 32.2, 66.1, 70.3],
     f'{MSRVTT}/eval_evcap_top7_bs1_no_rerank_prompt.json'),
    ('(3) + Re-ranking', [86.5, 49.9, 32.3, 66.5, 70.7],
     f'{Q}/eval_evcap_top7_bs1_prompt.json'),
    ('(4) + Structured Prompt', [85.6, 50.2, 32.4, 66.5, 71.1],
     f'{QV}/eval_evcap_top7_bs1_load_video_feature_prompt2.2.json'),
    ('(5) + Fusion only', [86.4, 49.4, 32.4, 66.1, 70.9],
     f'{Q}/eval_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_no_rerank_prompt5.json'),
    ('(6) Full Model (Ours)', [86.7, 50.0, 32.5, 66.7, 72.2], OUR_FULL),
]

PRE = 'eval_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear'
T3 = [
    ('No Re-ranking', [86.4, 49.4, 32.4, 66.1, 70.9], f'{Q}/{PRE}_no_rerank_prompt5.json'),
    ('BLEU@1',        [86.8, 49.9, 32.3, 66.5, 71.2], f'{Q}/{PRE}_rerank_by_bleu1_prompt5.json'),
    # NB: this run's metrics were written to a file misnamed *_generated_captions.json
    ('METEOR',        [86.7, 49.9, 32.5, 66.7, 71.5], f'{Q}/{PRE}_rerank_by_meteor_prompt5_generated_captions.json'),
    ('Rouge-L',       [86.7, 50.0, 32.5, 66.7, 72.2], f'{TXT}/{PRE}_prompt5_review.json'),
    ('CIDEr',         [86.3, 50.2, 32.5, 66.9, 71.5], f'{Q}/{PRE}_rerank_by_cider_prompt5.json'),
    ('BERTScore',     [86.0, 49.4, 32.3, 66.5, 70.4], f'{Q}/{PRE}_rerank_by_bertscore_F1_prompt5.json'),
]

T4_PAPER = {
    1: [86.7, 50.7, 32.5, 66.9, 71.2], 2: [86.7, 50.1, 32.5, 66.5, 71.0],
    3: [86.6, 50.2, 32.5, 66.7, 71.7], 4: [86.5, 50.2, 32.4, 66.6, 71.7],
    5: [86.6, 50.3, 32.6, 66.7, 71.7], 6: [86.7, 50.3, 32.7, 67.0, 71.8],
    7: [86.7, 50.0, 32.5, 66.7, 72.2], 8: [86.2, 49.8, 32.6, 66.7, 71.5],
    9: [86.5, 50.1, 32.6, 66.7, 71.0], 10: [86.6, 50.1, 32.6, 66.7, 71.6],
}
T4 = [(f'k={k}', v,
       f'{QV}/eval_evcap_top{k}_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5.json')
      for k, v in T4_PAPER.items()]


def get(path):
    p = path if path.startswith('/') else os.path.join(ROOT, path)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        m = json.load(f)
    return [m[k] * 100 for k in ('Bleu_1', 'Bleu_4', 'METEOR', 'ROUGE_L', 'CIDEr')]


def show(title, rows):
    print(f'\n== {title}')
    print(f'{"row":26s} {"source artifact":34s} {"B1":>14s} {"B4":>14s} {"M":>14s} {"R":>14s} {"C":>14s}  |d|max')
    worst = 0.0
    for name, paper, path in rows:
        ours = get(path)
        if ours is None:
            print(f'{name:26s} {"MISSING":34s}')
            continue
        d = [o - p for o, p in zip(ours, paper)]
        mx = max(abs(x) for x in d)
        worst = max(worst, mx)
        cells = ' '.join(f'{o:6.1f}({x:+.1f})' for o, x in zip(ours, d))
        tag = 'exact' if mx < 0.05 else 'DIFF'
        print(f'{name:26s} {os.path.basename(path)[:34]:34s} {cells}  {mx:.2f} {tag}')
    print(f'  -> max absolute deviation: {worst:.2f}')


show('Table 2 (module ablation, MSR-VTT)', T2)
show('Table 3 (re-ranking metric ablation, MSR-VTT)', T3)
show('Table 4 (retained captions k, MSR-VTT)', T4)
