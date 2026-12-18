# UARCap Next-Gen PyTorch Implementation (`U-IDF`, `SC-VRSS`, `VV-ABG`) — Validity-Fixed `v2`

Production-ready PyTorch execution chain (`v5_validity_fixed_v2_20261218`, merged with Linux server fixes `280a9510`), single-source-of-truth gate lock (`PROTOCOL_LOCK_GATES.json` v2), real Vicuna tokenizer single-string `p_after` parity (`V5-S1`), zero-leak `q_abs >= ret_end` `VV-ABG` gating (`V5-S2`), EVCap `end_sym="\n"` + word-chain-rule IDF + production `search.py:beam_search` compatibility (`V5-S3`), honest non-submodular `SC-VRSS` specification (`V5-M1`), and strict cache/protocol invalidation forbidding reuse of pre-fix `be12c083`/`280a9510` caches. See `V5_VALIDITY_FIXES_CHANGELOG.md`.

> **Strict Separation**: Contains ONLY validity fixes restoring original V5 semantics (no `H_risk`/`U-SMI` or `SC-VRR` mixed in). Does NOT modify `V4.2` frozen protocols or interrupt running server tasks.

## Key Components

| Path | Role |
|---|---|
| `configs/PROTOCOL_LOCK_GATES.json` | **Single Source of Truth** for Gate 0–3 thresholds, `train_512`-only IDF split, sealed-test guard (`video >= 7010` forbidden), and frozen production prompt/beam-5 settings |
| `configs/SERVER_ASSET_AUDIT.json` | Verbatim server asset inventory from `992a6f90` distinguishing `VERIFIED_STATIC`, `PARTIAL`, `MISSING`, `PENDING_V42_ISOLATION`, and `SERVER_RUNTIME_UNVERIFIED` |
| `REVISED_COMPUTE_BUDGET.md` | Decomposed Low/Mid/High GPU-hour, VRAM, and disk envelope to be calibrated empirically in Gate 0 |
| `src/uarcap_next_gen/protocol_lock.py` | Sealed-test hard guard + zero-GPU runtime asset auditor (`verify-assets`) |
| `src/uarcap_next_gen/gpu_ledger.py` | Independent per-gate GPU authorization JSON verifier + crash-resumable `PersistentGPUBudgetLedger` (wall clock, beam-5 decodes, U-IDF passes, backward steps, cache hits, peak VRAM, output disk bytes) |
| `src/uarcap_next_gen/cohort_builder.py` | Strict `train_512` / `heldout_dev` source-isolated split resolver, compliant 8-set Gate 0 cohort generator + validator, and mandatory Gate 1–3 media-isolation & `E`-row/CSV mapper |
| `src/uarcap_next_gen/u_idf_scorer.py` | Production `TrainingCorpusIDF` (SentencePiece/BPE multi-subword alignment), `EVCapPromptBuilder`, and KV-cached `UIDFReferenceScorer` (legacy tuple, HF `4.46.0` `DynamicCache`, and HF `5.x`) |
| `src/uarcap_next_gen/sc_vrss_torch.py` | Million-scale memmap-chunked `ChunkedCorpusScaleCalibrator`, `MultiAspectQueryAdapterTorch`, real 2-layer `XCLIPStage2Conditioner`, and `VisualResidualSetSelectorTorch` |
| `src/uarcap_next_gen/vv_abg_torch.py` | Zero-initialized `VisualVerifiedAttentionBiasGateTorch` + universal `VVABGAttentionContext` pre-hook (`evcap_external/models/modeling_llama.py`, HF `4.46.0` SDPA/`DynamicCache`, HF `5.x`, `num_beams=5`, `gradient_checkpointing`) |
| `src/uarcap_next_gen/server_loaders.py` | Verified server X-CLIP, EVCap/Vicuna, Q-Former cache resolver, `safe_torch_load`, `resolve_v42_ptb_scorer_class`, streaming `VideoUFO.csv` loader, and non-blocking `gpu.lock` |
| `src/uarcap_next_gen/gates_runner.py` | Tie-aware average-midrank Spearman Gate 0 runner, isolation-bound Gate 1 runner (hard-banning recall-as-U-IDF PASS), `VV-ABG` compatibility auditor, and prerequisite blocker |
| `src/uarcap_next_gen/gate2_runner.py` | End-to-end Gate 2 runner: resumable teacher labeling, 8-arm training (`orig_xclip`, `replug_nll`, 6 `SC-VRSS` presets), `.pt` checkpoints, slate-deduplicated eval cache, 10,000-resample source-clustered paired bootstrap, and `patch_coverage` component pruning |
| `src/uarcap_next_gen/gate3_runner.py` | End-to-end Gate 3 runner: 16-video zero-init probe, epoch-checkpointed resumable `VV-ABG` counterfactual training, clean + full dev evaluation, and synergy/retention source-clustered paired bootstrap |
| `scripts/uarcap_next_gen_cli.py` | Full production CLI covering `verify-assets`, `recompute-budget`, `issue-gpu-auth`, `build-gate0-cohort`, `gate0-u-idf-audit`, `gate1-stage1-recall-audit`, `vv-abg-compat-check`, `gate2-check-ready`, `gate2-run-retriever-shootout`, `gate3-check-ready`, and `gate3-run-vv-abg-audit` |
| `tests/test_pytorch_models_and_gates.py` | Automated real PyTorch & end-to-end execution-chain test suite |

## Server Execution Sequence (Run ONLY After Media Isolation PASS, Per-Gate Authorization & Free `gpu.lock`)

```bash
PY=/home/bn/uarcap_v3_runtime/venv_preflight/bin/python
CLI=research/uarcap_next_gen_pytorch/scripts/uarcap_next_gen_cli.py
CFG=research/uarcap_v42_frozen_pilot/configs/server_asset_paths_from_handoff.json
RUN=/home/bn/videoufo_research/next_gen_runs_v2_validity_fixed
ISO=/home/bn/videoufo_research/v42_isolation/MEDIA_ISOLATION_RECEIPT.json

# Step 0 (Zero-GPU): Verify server assets & mint explicit per-gate authorization JSONs
$PY $CLI verify-assets --output-json $RUN/ASSET_AUDIT_RUNTIME.json
$PY $CLI issue-gpu-auth --gate build_gate0_cohort --max-wall-seconds 1800 --max-beam5-decodes 0 --max-u-idf-passes 0 --output-json $RUN/auth_cohort.json
$PY $CLI issue-gpu-auth --gate gate0_u_idf_audit --max-wall-seconds 5400 --max-beam5-decodes 1024 --max-u-idf-passes 2300 --output-json $RUN/auth_gate0.json
$PY $CLI issue-gpu-auth --gate gate1_stage1_recall_audit --max-wall-seconds 7200 --max-beam5-decodes 0 --max-u-idf-passes 4500 --output-json $RUN/auth_gate1.json
$PY $CLI issue-gpu-auth --gate vv_abg_compat_check --max-wall-seconds 600 --max-beam5-decodes 5 --max-u-idf-passes 0 --max-backward-steps 4 --output-json $RUN/auth_vv_compat.json

# Step 1: Build compliant 128-source x 8-set Gate 0 cohort
$PY $CLI build-gate0-cohort --server-config $CFG --isolation-receipt $ISO \
  --output-json $RUN/gate0_cohort.json \
  --auth-token-file $RUN/auth_cohort.json --budget-ledger $RUN/ledger_cohort.json --authorize-gpu

# Step 2: Gate 0 real-model U-IDF vs 5-beam PTB CIDEr audit (train_512-only IDF)
$PY $CLI gate0-u-idf-audit --server-config $CFG --gate0-cohort-json $RUN/gate0_cohort.json \
  --output-dir $RUN/gate0 \
  --auth-token-file $RUN/auth_gate0.json --budget-ledger $RUN/ledger_gate0.json --authorize-gpu

# Step 3 (ONLY if Gate 0 PASS/PIVOT): Gate 1 chunked 1M recall + mandatory U-IDF ceiling + isolation audit
$PY $CLI gate1-stage1-recall-audit --server-config $CFG --isolation-receipt $ISO \
  --output-dir $RUN/gate1 \
  --auth-token-file $RUN/auth_gate1.json --budget-ledger $RUN/ledger_gate1.json --authorize-gpu

# Step 4: VV-ABG real Vicuna-7B zero-init + KV-cache + 5-beam + grad check
$PY $CLI vv-abg-compat-check --server-config $CFG --output-dir $RUN/vv_abg_compat \
  --auth-token-file $RUN/auth_vv_compat.json --budget-ledger $RUN/ledger_vv_compat.json --authorize-gpu

# Step 5 (ONLY after separate Gate 2 authorization & Gate 0+1 PASS): Full 8-arm Gate 2 shootout
$PY $CLI issue-gpu-auth --gate gate2_retriever_shootout --max-wall-seconds 28800 --max-beam5-decodes 7500 --max-u-idf-passes 19000 --max-backward-steps 45000 --output-json $RUN/auth_gate2.json
$PY $CLI gate2-run-retriever-shootout --server-config $CFG \
  --gate0-receipt $RUN/gate0/GATE0_U_IDF_AUDIT_RECEIPT.json \
  --gate1-receipt $RUN/gate1/GATE1_STAGE1_RECALL_RECEIPT.json \
  --isolation-receipt $ISO --output-dir $RUN/gate2 \
  --auth-token-file $RUN/auth_gate2.json --budget-ledger $RUN/ledger_gate2.json --authorize-gpu

# Step 6 (ONLY after separate Gate 3 authorization & Gate 2 + VV-ABG compat PASS): Full Gate 3 VV-ABG audit
$PY $CLI issue-gpu-auth --gate gate3_vv_abg_dual_side --max-wall-seconds 18000 --max-beam5-decodes 2500 --max-u-idf-passes 0 --max-backward-steps 7000 --output-json $RUN/auth_gate3.json
$PY $CLI gate3-run-vv-abg-audit --server-config $CFG \
  --gate2-receipt $RUN/gate2/GATE2_RETRIEVER_SHOOTOUT_RECEIPT.json \
  --vv-compat-receipt $RUN/vv_abg_compat/VV_ABG_COMPAT_RECEIPT.json \
  --isolation-receipt $ISO --output-dir $RUN/gate3 --enable-grad-checkpointing \
  --auth-token-file $RUN/auth_gate3.json --budget-ledger $RUN/ledger_gate3.json --authorize-gpu
```

## Verification Boundary

- **Verified on Windows laptop (`torch 2.16.0+cpu`, `transformers 5.27.1`)**: All automated PyTorch & end-to-end execution-chain tests, exact `scipy.stats.spearmanr` tie-handling parity, `FrozenPTBCIDErScorer` import & `train_512`-only IDF isolation, Gate 0 cohort builder/validator, Gate 1 isolation & no-U-IDF blocking, Gate 2 & Gate 3 training/checkpoint/crash-resume/bootstrap pipelines, `PersistentGPUBudgetLedger` cap enforcement, and exact server `transformers 4.46.0` `DynamicCache` + SDPA + `safe_torch_load` compatibility replicas.
- **Pending real Ubuntu A6000 GPU verification (`torch 2.2.0+cu121`, `transformers 4.46.0`)**: Actual server Vicuna-7B FP16 timings/VRAM, Gate 0–3 scientific verdicts, and any real CIDEr improvement. Stop expanding new algorithms until real GPU Gate 0–1 results return.
