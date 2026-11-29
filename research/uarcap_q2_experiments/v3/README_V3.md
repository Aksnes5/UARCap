# UARCap Q2 / V3 zero-human execution

**Branch:** `antigravity/uarcap-q2-v3-zero-human-official-ground-truth`
**Human annotations added:** 0
**Human adjudication gates:** 0
**User video-review gates:** 0

## What this directory contains

- `protocol/` — frozen protocol, official-truth audit, leakage/denominator audit,
  statistical plan, blocker matrix, incomplete-arm decision, systemd/recovery record.
- `queue/V3_ZERO_HUMAN_TASK_QUEUE.json` — the only runner queue.
- `scripts/run_vidhalluc_mcq_qwen.py` — official VidHalluc ACH MCQ intervention.
- `scripts/run_vidhalluc_mcq_videollama.py` — frozen EVCap/Video-LLaMA option-text scorer.
- `scripts/eval_vidhalluc_intervention.py` — official-answer paired statistics.
- `scripts/run_text_only_diagnostics.py` — no-video text/evidence diagnostics.
- `scripts/eval_carebench_pycoco.py` — existing local `pycocoevalcap` metrics.
- `scripts/capst_local_judge.py` — adapted local Gemma CapST reproduction (not official).
- `scripts/v3_secondary_analysis.py` — CPU-only secondary analyses.
- `scripts/v3_runner.py` — resumable single-GPU task runner.
- `scripts/postfull_orchestrator.py` — one-shot queue/state repair after the full run.
- `paper/V3_PAPER_DRAFT.md` — manuscript draft generated from persisted artifacts.

## Runtime roots

- State/queue/outputs: `/home/bn/uarcap_q2_runtime/v3`
- Frozen V2 predictions: `/home/bn/uarcap_q2_runtime/outputs/...`
- Runtime services: `~/.config/systemd/user/uarcap-v3-*.service`

## Formal results (current)

| Result | Value |
|---|---|
| VidHalluc Qwen A0 | 98.63% (2,745/2,783) |
| VidHalluc Qwen NEG | 97.77% (2,721/2,783) |
| NEG − A0 | −0.86 pp; source-cluster 95% CI [−1.29, −0.49]; Holm p = 1.52e−5 |
| Text-only (no video) | 81.57% |
| Evidence-only positive | 90.66% (728 items) |
| Evidence-only negative | 57.97% (728 items) |
| Video-LLaMA option-text full | 11,860/11,860 rows; A0 46.39%, NEG 44.30% |
| Video-LLaMA NEG − A0 | −2.08 pp; source-cluster 95% CI [−2.79, −1.34]; Holm p = 5.35e−8 |
| Video-LLaMA POS_EXTERNAL − A0 | +2.20 pp; Holm p = 0.00463 |
| Adapted CapST smoke | 6 rows; 18 calls; 2 parse failures; not official CapST |

The Video-LLaMA full result is complete. The adapted CapST full result is not complete until
its `CAPST_LOCAL_SUMMARY.json` says `COMPLETED`; a failed engine attempt is preserved in the log.

## Reproduction commands

```bash
# Full Video-LLaMA (already launched by the runner)
env PYTHONPATH=/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/venv/bin/python \
  scripts/run_vidhalluc_mcq_videollama.py \
  --manifest /home/bn/uarcap_q2_runtime/v3/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl \
  --out-dir /home/bn/uarcap_q2_runtime/v3/outputs/videollama_optiontext_full \
  --limit 2783 --conditions A0,NEU,NEG,POS_EXTERNAL,POS_ORACLE_SELF

# Official-answer evaluator
/home/bn/anaconda3/envs/videollama2/bin/python scripts/eval_vidhalluc_intervention.py \
  --manifest /home/bn/uarcap_q2_runtime/v3/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl \
  --predictions /home/bn/uarcap_q2_runtime/v3/outputs/videollama_optiontext_full/predictions.jsonl \
  --out-dir /home/bn/uarcap_q2_runtime/v3/outputs/videollama_optiontext_full/eval

# Secondary CPU analyses
/home/bn/anaconda3/envs/videollama2/bin/python scripts/v3_secondary_analysis.py
```

## Boundaries

- No new dataset, no V4, no new human labels.
- NEG is a controlled official-negative text intervention, not natural retrieval noise.
- A0 is 98.63%; ceiling compression is explicit.
- POS_EXTERNAL (728 items) does not survive Holm correction.
- 32/64-frame and modality-missing arms are withdrawn if predictions are absent; see
  `protocol/V3_INCOMPLETE_ARMS_DECISION.md`.
- Adapted CapST is not the official Azure GPT CapST metric.
- No credentials, model weights, videos, or private keys are committed.
