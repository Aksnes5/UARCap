# Revised Real Compute, VRAM & Disk Budget Audit (Revoking the Unverified 5.5h Draft Estimate)

**Date**: 2026-12-18  
**Critical Correction**: The earlier `5.50 GPU-hour` figure in `research/uarcap_open_research_next_gen_20261218/SERVER_MINIMAL_EXPERIMENT_PLAN.md` was an **unverified analytical lower bound** that under-counted:
1. Real `R=20` KV-cache batching latency vs single-sequence latency on Vicuna-7B FP16 (`~130` prompt tokens + `20 × 18` ref tokens),
2. Real 5-beam decode overhead in `evcap_external/search.py` (note `search.py` calls `inputs_opt.repeat_interleave(num_beams, dim=0)` AND `model.generate(num_beams=5)` — actual latency must be measured empirically on A6000!),
3. Full multi-arm ablation evaluation in Gate 2 (8 arms × 256 dev videos × 2–4 scales × `k=5, 7`),
4. `VV-ABG` gradient-checkpointed backward recompute overhead (`~1.35×`–`1.6×` forward) across 3 counterfactual prompt variants per video,
5. Model cold-load / time-slicing overhead (`~45–90s` per swap between X-CLIP FP32 and Vicuna-7B FP16), and
6. Disk storage for caches, hubness/density arrays, and checkpoints.

**Rule**: **NO timing below is treated as a verified server budget until Gate 0 / Gate 1 measures the actual A6000 per-operation timings on-device!** Every primitive is tagged `MEASURED_SERVER` or `UNMEASURED_ESTIMATE`.

---

## 1. Primitive Cost Basis & Uncertainty Bounds (Single RTX A6000 48 GiB)

| Primitive Operation | Provenance Tag | Optimistic (Low) | Realistic (Mid) | Conservative (High) | Peak VRAM Est. |
|---|---|---:|---:|---:|---:|
| Load Vicuna-7B FP16 + EVCap (`eval`) | `MEASURED_SERVER` (`V2_RESULTS_SUMMARY`, `~0.034h` across runs) | `35 s` | `55 s` | `90 s` | `14.5 GiB` |
| Load X-CLIP `k600_16_16.pth` FP32 | `UNMEASURED_ESTIMATE` | `8 s` | `15 s` | `25 s` | `1.2 GiB` |
| `E [1.09M, 512]` chunked hubness+density (1× offline) | `UNMEASURED_ESTIMATE` (chunked `32K × 2048` / `32K × 8192`) | `25 s` | `60 s` | `150 s` | `2.8 GiB` |
| `SC-VRSS` Stage-1 chunked `1.09M` top-$M$ (`H=4` heads) | `UNMEASURED_ESTIMATE` (34 chunks of `32K × 512`) | `0.008 s` | `0.025 s` | `0.060 s` | `2.2 GiB` |
| Exact full-corpus X-CLIP `1.09M` FP32 scan (`prompts_generator`) | `MEASURED_SERVER` (V3 chain_b/c `~1000s / 2990` in FP16; FP32 `~2.5–4×`) | `1.50 s` | `3.20 s` | `5.50 s` | `11.0 GiB` |
| Stage-2 X-CLIP `M=128` FP32 cross-attn | `UNMEASURED_ESTIMATE` (`128 / 1,091,712` of full scan) | `0.003 s` | `0.008 s` | `0.020 s` | `1.8 GiB` |
| `U-IDF` KV-cached `R=20` refs (1 prompt + batched 20-ref) | `UNMEASURED_ESTIMATE` (`MUST MEASURE IN GATE 0!`) | `0.045 s` | `0.095 s` | `0.220 s` | `18.5–22.0 GiB` |
| Production `5-beam` decode (`search.py:beam_search`) | `MEASURED_SERVER` (V3 `~1.0–1.6 s/vid` on A6000) | `0.95 s` | `1.35 s` | `2.10 s` | `17.5–21.0 GiB` |
| `VV-ABG` 1 backward step (frozen Vicuna FP16 + grad ckpt, 1.5M params) | `UNMEASURED_ESTIMATE` (`MUST MEASURE IN GATE 3!`) | `0.14 s` | `0.28 s` | `0.55 s` | `24.0–31.0 GiB` |

---

## 2. Exact Operation Counts & Re-Audited GPU-Hour Ranges by Gate

### Gate 0 — Real `U-IDF` Alignment & Primitive Timing Calibration (**Run FIRST!**)
- **Exact workload**:
  - `128` train_512 videos × `8` distinct candidate sets = **`1,024` `U-IDF` KV-cached `R=20` evaluations** + **`128` empty-set ($S=\emptyset$) baselines** (`1,152` KV-cached passes total);
  - **`1,024` real `5-beam` decodes** on those exact `128 × 8` sets (zero overlap with `test2690`/`test2990`);
  - Optional: `1,000` cached U0 action prompts (`U-IDF` only, reusing existing cached CIDEr — `0` extra decodes!).
- **Exact GPU time range**:
  - Low: `(2152 * 0.045 + 1024 * 0.95 + 60) / 3600 = 0.31 h`
  - Mid: `(2152 * 0.095 + 1024 * 1.35 + 90) / 3600 = 0.46 h`
  - High: `(2152 * 0.220 + 1024 * 2.10 + 150) / 3600 = 0.77 h`
- **Disk cost**: `< 25 MB` (JSON receipts + per-video `U-IDF` & beam cache).
- **Important Output**: Gate 0 logs **measured wall-clock sec/op and peak `cuda.max_memory_allocated`** for BOTH `U-IDF` KV-cache and `5-beam` decode, automatically recalibrating Gate 2/3 projections before spending another minute!

### Gate 1 — Real Million-Scale Chunked Stage-1 Recall & Hubness Audit (**Run SECOND!**)
- **Exact workload** (`256` held-out disjoint videos from `split1683 \ train_512`, `0` beam decodes!):
  - Precompute chunked hubness & density on `100K`, `500K`, `FULL (812,932 dedup)` (3× offline passes);
  - Exact full-corpus X-CLIP reference top-128 on `256` videos at `500K` and `FULL` (`256 × 2` full scans — **NOTE**: this reference oracle scan is the dominant cost of Gate 1!);
  - Stage-1 chunked multi-aspect top-`128/256` on `256 × 3` scales (`< 20 s` total);
  - `U-IDF` oracle ceiling scoring on top-32 unique candidates per pool (`256 × 2 scales × 48` unique prompts ≈ `24,576` single-caption KV-cached passes — **Wait!** To keep Gate 1 ultra-lean, evaluate `U-IDF` ceiling on **`64` stratified videos × 32 unique union candidates × 2 scales = `4,096` KV-cached passes** while measuring exact Recall@128/256 on ALL `256` videos!).
- **Exact GPU time range** (with `256`-video exact recall + `64`-video `U-IDF` ceiling):
  - Low: `(3*25 + 256*2*1.50 + 4096*0.045 + 90) / 3600 = 0.31 h`
  - Mid: `(3*60 + 256*2*3.20 + 4096*0.095 + 150) / 3600 = 0.65 h`
  - High: `(3*150 + 256*2*5.50 + 4096*0.220 + 240) / 3600 = 1.22 h`
- **Disk cost**: `~45 MB` (`hubness`/`density` FP32 arrays for 100K/500K/FULL + recall manifests).

### Gate 2 — Retriever Shootout + Full 8-Arm Ablation (Only After Gate 0 & 1 PASS!)
- **Exact workload**:
  - Label `512` train sources (`512` canonical source videos × `35` sequential marginal `U-IDF` passes = **`17,920` KV-cached passes**; note using 1 canonical video/source avoids redundant source-correlated labeling!).
  - Train `REPLUG-NLL` + `6` `SC-VRSS` ablation arms (`< 0.15 h` total on cached `U-IDF` trajectories!).
  - Evaluate `8` arms × `256` dev videos × `3` scales (`100K`, `500K`, `FULL`) at `k=5` + top-4 arms at `FULL k=7` = **`7,168` real `5-beam` decodes** (with cross-arm prompt deduplication typically saving `~15–25%` -> `~5,700` physical decodes!).
- **Exact GPU time range** (honestly much higher than the old `2.0h` draft because of 8 full ablation arms!):
  - Low: `(17920*0.045 + 5700*0.95 + 540) / 3600 = 1.88 h`
  - Mid: `(17920*0.095 + 5700*1.35 + 900) / 3600 = 2.86 h`
  - High: `(17920*0.220 + 7168*2.10 + 1500) / 3600 = 5.69 h`
- **Disk cost**: `~180 MB` (label caches + 8 arm checkpoints + beam prediction caches).

### Gate 3 — Dual-Side `VV-ABG` Compatibility, Stability & Synergy Audit (Only After Gate 2 PASS!)
- **Exact workload**:
  - Zero-init + KV-cache + beam-search equivalence on `16` videos (`< 2 min`);
  - Train `VV-ABG` (`1.5M` params) on `512` train sources (`709` videos × `3` counterfactual prompt variants × `3` epochs = **`6,381` checkpointed backward steps**);
  - Evaluate `3` arms (`SC-VRSS + VV-ABG`, `Orig + VV-ABG`, plus `10K` retention check on `256` videos) × `3` scales (`10K/clean`, `500K`, `FULL`) = **`~2,304` real `5-beam` decodes**.
- **Exact GPU time range**:
  - Low: `(6381*0.14 + 2304*0.95 + 300) / 3600 = 0.94 h`
  - Mid: `(6381*0.28 + 2304*1.35 + 480) / 3600 = 1.49 h`
  - High: `(6381*0.55 + 2304*2.10 + 720) / 3600 = 2.52 h`
- **Disk cost**: `~60 MB` (`VV-ABG` checkpoint `~6 MB` + prediction caches).

---

## 3. Summary Table: Realistic Budget Envelope vs. Revoked 5.5h Draft

| Gate | Beam-5 Decodes | KV-Cached `U-IDF` Passes | Backward Steps | Optimistic | Realistic (Mid) | Conservative (High) | Peak VRAM Est. | Disk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gate 0** *(Run First!)* | `1,024` | `2,152` | `0` | `0.31 h` | **`0.46 h`** | `0.77 h` | `18.5–22.0 GiB` | `25 MB` |
| **Gate 1** *(Run Second!)* | `0` | `4,096` | `0` | `0.31 h` | **`0.65 h`** | `1.22 h` | `18.5–22.0 GiB` | `45 MB` |
| **Gate 0 + Gate 1 Subtotal** | **`1,024`** | **`6,248`** | **`0`** | **`0.62 h`** | **`1.11 h`** | **`1.99 h`** | **`<= 22.0 GiB`** | **`70 MB`** |
| **Gate 2** *(8-Arm Ablations)* | `~5,700–7,168` | `17,920` | `~0` (small MLP) | `1.88 h` | **`2.86 h`** | `5.69 h` | `18.5–22.0 GiB` | `180 MB` |
| **Gate 3** *(`VV-ABG`)* | `2,304` | `0` | `6,381` | `0.94 h` | **`1.49 h`** | `2.52 h` | `24.0–31.0 GiB` | `60 MB` |
| **Total Gates 0–3 (If All Pass)** | `~9,028–10,496` | `24,168` | `6,381` | **`3.44 h`** | **`5.46 h`** | **`10.20 h`** | **`<= 31.0 GiB`** | **`310 MB`** |

**Key Engineering Takeaway**:
- **Do NOT authorize all 4 gates blindly!** Authorize **ONLY Gate 0 + Gate 1 first (`~0.6–2.0 h` worst-case, `~1.1 h` realistic, `70 MB` disk)**!
- Gate 0 measures exact on-device sec/op and peak VRAM, and Gate 1 proves whether Stage-1 million-scale recall actually unlocks deep candidates. Only if BOTH pass do we spend `~2.9–5.7 h` on Gate 2's 8-arm ablations!
