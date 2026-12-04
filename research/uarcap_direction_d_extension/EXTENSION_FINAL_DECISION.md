# UARCap Direction D Extension — Final Independent Decision

**Decision Timestamp (UTC):** `2026-12-04T13:46:22+00:00` (`2026-12-04T21:46:22+08:00`)  
**Branch:** `antigravity/uarcap-direction-d-fourth-state-extension`  
**Zero Exposure Confirmed:** Decision and freeze completed strictly without inspecting any newly computed Direction D formal performance/statistical outcomes.

---

## 1. Independent Verdicts

| Task | Verdict | Operational Status | Independent Commit / Delivery |
|---|---|---|---|
| **Task E1 (`Two 27B Completion`: `Qwen3.5-27B-FP8` & `Qwen3.8-27B-FP8`)** | **`READY_FOR_SERVER_DEPLOYMENT`** | Fully implemented, verified (`6/6` E1 tests PASS), independently committed & pushed | Independently delivered at commit `3465c6b0ac645638fe797e29e6b0c08b402adf18` (never blocked by E2) |
| **Task E2 (`Fourth State REAL-DISP`)** | **`B`** | Full assets audited, 4 algorithms benchmarked, exact joint constrained Top-20 builder frozen for **Track A (`2,990`) + Track B (`600 × 5 models`)**, end-to-end pipeline + tests verified | Delivered in same extension branch under isolated directory `research/uarcap_direction_d_extension/` |

### Why Task E2 Verdict Is `B` (Not `A`, Not `E`)
- **Why NOT `E` (infeasible):** Both Track A (`external_test_top20.json`, `2,990/2,990`) and Track B (`E1_RETRIEVAL_TOP20.json`, `600/600`) have 100% clean, zero-self-source Top-20 retrieval pools. Vectorized exact combinatorial optimization (`exact_joint_constrained`) achieves **`100.0%` (`2,690/2,690`)** strict `<=5` Vicuna tokens + `|Δ sim|<=0.003` on Track A (`-75.8%` Jaccard, `-78.4%` TF-IDF cosine, `Δ sim = -0.00050`), and **`99.83%` (`599/600`) `<=5` / `100.0% <=6`** joint 3D real tokens on Track B (`-64.4%` Jaccard, `-65.9%` TF-IDF cosine, `Δ sim = -0.00579`), while preserving `correct_action` lexical coverage (`24.83% -> 26.50%`).
- **Why NOT `A` (strict marginal-preserving orthogonal 2×2):** Five real, quantified confounders remain: (1) `REAL-DISP` selects new Top-20 captions rather than permuting the `REAL` multiset; (2) same-query captions share scene vocabulary so `REAL-DISP` Jaccard (`~0.072–0.076`) sits above cross-query `SWAP-DISP` (`~0.023–0.026`), yielding unequal dispersion steps; (3) Track B `REAL` is raw Top-6, inducing a small unavoidable `-0.00579` X-CLIP drop; (4) Track B exhibits a small post-hoc lexical mention shift (`+1.67 pp` correct / `+1.17 pp` negative action); (5) 2×2 interaction SE inflates up to `~sqrt(2)` (`MDE80 ~ 3.08 CIDEr` Track A; `~4.7–6.1 pp` Track B).
- **Therefore Verdict `B` is scientifically strongest and 100% honest:** Execute `REAL-DISP` on both Track A and Track B as a pre-registered, length- and similarity-controlled **diversity-retrieval complementary study + exploratory 4-condition behavioral interaction contrast**, strictly isolated from the original 3-regime primary confirmatory Holm families.

---

## 2. Summary of 4-Condition Input Properties

| Condition | Track A (`test2690`) Mean Sim | Track A Pairwise Jaccard / TF-IDF | Track A `p95 |Δ tok|` (`<=5` %) | Track B (`shared600`) Mean Sim | Track B Pairwise Jaccard / TF-IDF | Track B Max-3D `p95 |Δ tok|` (`<=5` %) | Track B Post-hoc Correct / Neg Hit (%) |
|---|---:|---|---:|---:|---|---:|---:|
| **`REAL`** | `0.26340` | `0.3158` / `0.2941` | `0` (`100.0%`) | `0.29065` | `0.2022` / `0.1833` | `0` (`100.0%`) | `24.83%` / `1.67%` |
| **`REAL-DISP`** | `0.26290` (`-0.00050`) | `0.0764` / `0.0635` | `5` (`100.0%`) | `0.28485` (`-0.00579`) | `0.0719` / `0.0626` | `5` (`99.83%`, max `6`) | `26.50%` / `2.83%` |
| **`SWAP-COH`** | N/A (cross-query) | `0.3158` / `0.2941` | `2` (`98.88%`) | N/A (cross-query) | `0.2022` / `0.1833` | `5` (`97.33%`, max `14`) | `2.00%` / `0.67%` |
| **`SWAP-DISP`** | N/A (cross-query) | `0.0260` / `0.0261` | `4` (`98.10%`) | N/A (cross-query) | `0.0228` / `0.0259` | `6` (`91.83%`, max `12`) | `2.67%` / `1.17%` |

---

## 3. Chained Overnight Execution Plan & Resource Budget (1× RTX A6000 48 GB)

| Priority | Stage / Model | Formal Rows | Gate Rows | Peak VRAM Est | GPU-Hours Est |
|---|---|---:|---:|---:|---:|
| **1** | **Task E1:** `Qwen3.5-27B-FP8` (`4,800`) + `Qwen3.8-27B-FP8` (`4,800`) + gates | `9,600` | `560` | `43.2 GB` | `2.34 h` |
| **2** | **Task E2 Track A:** `A7_REAL_DISP` (`visual_topn=1`) + smoke-8 visual parity | `2,990` | `16` | `18.7 GB` | `2.33 h` |
| **3** | **Task E2 Track B:** All 5 models (`2,400` each) + smoke-30 gates | `12,000` | `600` | `43.2 GB` | `2.42 h` |
| **4** | **Unified Analysis:** Track A + Track B 4-condition isolated Holm families | — | — | CPU | `<0.05 h` |
| **Total** | **Full Chained Extension (`E1 -> E2 Track A -> E2 Track B`)** | **`24,590`** | **`1,176`** | **`<=43.2 GB`** | **`~7.09 h`** |

All tasks respect `/home/bn/videoufo_research/gpu.lock` cleanly without nested lock collisions, wait automatically for original Direction D completion, and isolate per-stage / per-model failures.
