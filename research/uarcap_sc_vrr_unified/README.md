# UARCap Unified Pure-Retriever Package (`SC-VRR + EC-MULD`)

> **Base Branch**: `antigravity/uarcap-v5-validity-fixes-20261218` (`118c483f2f9ceeb2f93e56a798e12ace97f64bd1`)
> **Audit Reference**: `742be12ba6a87d71346bf20351f71d5438e6fa77`
> **Primary Architecture**: **Pure Retriever (`SC-VRR + EC-MULD`)** — ZERO generator-side gate by default (`~66K–131K` params, `<5 ms` overhead over `1.09M`). `IA-VBG` (~162 params) and `RLOO-Lite` (2-sample RLOO) are strictly isolated opt-in extensions in `optional_extensions.py`.

## Layout

| Path | Role |
|---|---|
| `configs/UNIFIED_PROTOCOL_LOCK.json` | Single Source of Truth binding fixed V5 and `SC-VRR` to identical splits, V4.2 `S3a` media-isolated nested chains, 5-beam decoder, and separated cache salts |
| `src/uarcap_sc_vrr/xclip_features.py` | Bounded-memory X-CLIP `q/I` (+ optional 16-frame `F_temp`) memmap store & chunked `1.09M` hubness calibrator |
| `src/uarcap_sc_vrr/beam5_cache.py` | Strictly 7-axis keyed atomic `PersistentBeam5GenerationCache` enabling safe Gate 0R -> Phase 2 reuse & forbidding incompatible mixing |
| `src/uarcap_sc_vrr/v5_sc_vrss_arm.py` | Real validity-fixed V5 `v5_sc_vrss_fixed` arm reusing `MultiAspectQueryAdapterTorch`, `XCLIPStage2Conditioner`, `VisualResidualSetSelectorTorch` & `risk_averse_listwise_kl_torch` |
| `src/uarcap_sc_vrr/sc_vrr_model.py` | Production PyTorch `SCVRRRetrieverTorch` (`UR-MaxSim`, chunked streaming, exact zero-init, live step-0 grad) + 8-arm registry + same-pool equal-compute baselines |
| `src/uarcap_sc_vrr/expansion_pool.py` | Real nested-corpus (`10k ⊂ 100k ⊂ 500k ⊂ full_isolated`) expansion-competition candidate pool builder |
| `src/uarcap_sc_vrr/usmi_distill.py` | Separated fixed `U-IDF` vs new `U-SMI (+ H_risk)` scorer (`u_smi_cache_v1`), Gate 0R, Gate 1b, and resumable `EC-MULD` + 4-pillar DiD shootout |
| `src/uarcap_sc_vrr/optional_extensions.py` | Opt-in `IA-VBG` (~162 params) + 1-param `Uniform-Ret-Bias` control + `RLOO-Lite` Stage-B calibrator |
| `scripts/uarcap_sc_vrr_cli.py` | Executable server/local CLI (`verify-protocol`, `gate1b-patch-residual-probe`, `gate0r-proxy-discriminate`, `train-and-eval-unified`, `optional-ia-vbg-check`) |
| `EXPERIMENT_REUSE_AND_INVALIDATION_MATRIX.json` | Machine-readable reuse vs mandatory recomputation rules |
| `UNIFIED_EXPERIMENT_CONVERGENCE_ZH.md` | P2 convergence plan & minimal discriminating experiment funnel |
| `SERVER_ACCEPTANCE_AND_BUDGET_REQUEST_ZH.md` | Copy-paste Linux A6000 acceptance commands & gated GPU budget request |
| `tests/test_sc_vrr_unified.py` | Comprehensive math, PyTorch, real-Llama, chunked streaming, expansion-pool, DiD & CLI tests |
