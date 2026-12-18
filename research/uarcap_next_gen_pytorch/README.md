# UARCap Next-Gen PyTorch Implementation (`U-IDF`, `SC-VRSS`, `VV-ABG`)

Production-ready PyTorch modules, single-source-of-truth gate lock, real server asset audit, revised compute budget envelope, automated real-model interface tests, and standalone CLI — built cleanly on top of open-research commit `df6abf9a9144b8d35cc7eb1b9f6c64d3bf7b5ccf` **without modifying any `V4.2` frozen protocol or running server tasks**.

## Key Components

| Path | Role |
|---|---|
| `configs/PROTOCOL_LOCK_GATES.json` | **Single Source of Truth** reconciling ALL Gate 0–3 thresholds, data splits, sealed-test rules (`video >= 7010` forbidden), and frozen production prompt/beam-5 settings |
| `configs/SERVER_ASSET_AUDIT.json` | Verbatim server asset inventory from `992a6f90` distinguishing `VERIFIED_STATIC`, `PARTIAL`, `MISSING` (`reserve 4830 q/I`), `PENDING_V42_ISOLATION`, and `SERVER_RUNTIME_UNVERIFIED` (`E_msrvtt_10k`, `val497 Q-Former`) |
| `REVISED_COMPUTE_BUDGET.md` | Revokes the earlier unverified `5.5h` draft; provides decomposed Low/Mid/High GPU-hour, VRAM, and disk bounds (`Gate 0+1 = 0.62–1.99h`, `70 MB` disk) to be calibrated empirically in Gate 0 |
| `src/uarcap_next_gen/protocol_lock.py` | Sealed-test hard guard + zero-GPU runtime asset auditor (`verify-assets`) |
| `src/uarcap_next_gen/u_idf_scorer.py` | Production PyTorch `TrainingCorpusIDF` (SentencePiece/BPE multi-subword alignment), `EVCapPromptBuilder` (exact prompt + retrieved token spans), and KV-cached `UIDFReferenceScorer` (legacy tuple AND HF `DynamicCache`) |
| `src/uarcap_next_gen/sc_vrss_torch.py` | Million-scale chunked `ChunkedCorpusScaleCalibrator` (memmap-safe, zero `[N,N]` allocation), `MultiAspectQueryAdapterTorch` chunked top-M search, real 2-layer `XCLIPStage2Conditioner`, and `VisualResidualSetSelectorTorch` with all **7 explicit ablation arms** (`orig_xclip` through `sc_vrss_full`, incl. `ablation_no_patch_cov`) |
| `src/uarcap_next_gen/vv_abg_torch.py` | Zero-initialized (`raw_alpha=0` with non-zero step-0 gradient `0.5`) `VisualVerifiedAttentionBiasGateTorch` + universal `VVABGAttentionContext` pre-hook compatible with BOTH `evcap_external/models/modeling_llama.py` AND modern HF `LlamaForCausalLM` (`eager`/`sdpa`, `DynamicCache`, `generate(num_beams=5)`, `gradient_checkpointing`) |
| `src/uarcap_next_gen/server_loaders.py` | Verified server X-CLIP, EVCap/Vicuna, Q-Former cache resolver, streaming `VideoUFO.csv` loader, and non-blocking `/home/bn/videoufo_research/gpu.lock` guard |
| `src/uarcap_next_gen/gates_runner.py` | Independent executable Gate 0, Gate 1, and `VV-ABG` compatibility audit runners + prerequisite blockers for Gate 2/3 |
| `scripts/uarcap_next_gen_cli.py` | Standalone CLI (`verify-assets`, `recompute-budget`, `gate0-u-idf-audit`, `gate1-stage1-recall-audit`, `vv-abg-compat-check`, `gate2-check-ready`, `gate3-check-ready`) |
| `tests/test_pytorch_models_and_gates.py` | Automated PyTorch real-interface test suite |

## Server Execution Sequence (Run ONLY After Authorization & Free `gpu.lock`)

```bash
# Step 0: Zero-GPU runtime asset audit (verifies paths, shapes, SHAs, missing assets)
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
  research/uarcap_next_gen_pytorch/scripts/uarcap_next_gen_cli.py verify-assets \
  --output-json /home/bn/videoufo_research/next_gen_runs/ASSET_AUDIT_RUNTIME.json

# Step 1: Print revised decomposed compute/VRAM/disk envelope
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
  research/uarcap_next_gen_pytorch/scripts/uarcap_next_gen_cli.py recompute-budget

# Step 2 (Authorized GPU ~0.31-0.77h): Independent Gate 0 U-IDF alignment + real timing calibration
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
  research/uarcap_next_gen_pytorch/scripts/uarcap_next_gen_cli.py gate0-u-idf-audit \
  --server-config research/uarcap_v42_frozen_pilot/configs/server_asset_paths_from_handoff.json \
  --gate0-cohort-json /home/bn/videoufo_research/next_gen_runs/gate0_cohort.json \
  --output-dir /home/bn/videoufo_research/next_gen_runs/gate0 \
  --authorize-gpu

# Step 3 (Authorized GPU ~0.31-1.22h, ONLY if Gate 0 PASS/PIVOT): Independent Gate 1 chunked 1M recall audit
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
  research/uarcap_next_gen_pytorch/scripts/uarcap_next_gen_cli.py gate1-stage1-recall-audit \
  --server-config research/uarcap_v42_frozen_pilot/configs/server_asset_paths_from_handoff.json \
  --output-dir /home/bn/videoufo_research/next_gen_runs/gate1 \
  --with-u-idf-ceiling \
  --authorize-gpu

# Step 4 (Authorized GPU <2 min): Independent VV-ABG zero-init + KV-cache + 5-beam + grad check on real Vicuna-7B
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
  research/uarcap_next_gen_pytorch/scripts/uarcap_next_gen_cli.py vv-abg-compat-check \
  --server-config research/uarcap_v42_frozen_pilot/configs/server_asset_paths_from_handoff.json \
  --output-dir /home/bn/videoufo_research/next_gen_runs/vv_abg_compat \
  --authorize-gpu
```

## Local CPU vs. Server GPU Verification Boundary

- **Verified on Windows laptop (CPU PyTorch)**: Exact PyTorch `nn.Module` interfaces, KV-cache vs full-concat `U-IDF` equivalence (`<1e-5`), memmap chunked `SC-VRSS` equivalence (`0` index diff), 7-arm gradient isolation, `VV-ABG` zero-init (`max_abs_diff=0.0`), KV-cache parity (`<1e-4`), `generate(num_beams=3)` exact parity, gradient-checkpointing backward flow, sealed-test hard blocks, and CLI smoke tests.
- **Pending real Ubuntu A6000 GPU verification**: Real Vicuna-7B FP16 timings/VRAM, real `U-IDF` vs 5-beam PTB CIDEr correlation (Gate 0), real 1.09M VideoUFO Stage-1 ceiling (Gate 1), and any actual captioning CIDEr improvement on MSR-VTT/VideoUFO.
