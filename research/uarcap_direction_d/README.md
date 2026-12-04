# UARCap Direction D — Three-Regime Matched Evidence Exchange (`REAL` vs. `SWAP-COH` vs. `SWAP-DISP`)

**Package ID:** `UARCAP_DIRECTION_D_CONTROLLED_EXCHANGE_V1`  
**Parent Frozen Paper (Fallback, Untouched):** `UARCap v3.0.2` (`f520d4e5f7ed30d5d07d1f6028bf51e442509cf5`)  
**Reused Frozen Assets:** Package 2 Formal Results (`4037461fcad554574f040461f40577ec9a5b38b3`), Package 2 Frozen Code (`5abffdc85b48ced8c19c66408a5b3f8b20ccfc5a`)  
**Development Branch:** `antigravity/uarcap-direction-d-controlled-exchange`  
**Status:** `READY_FOR_SERVER_DEPLOYMENT` (after local CPU tests & full-queue mock E2E PASS; zero GPU executed on Windows)

---

## 1. Scientific Scope & Strict Claim Boundaries

This package implements a **controlled behavioral intervention** across both **Track A (Video Captioning, MSR-VTT `test2690`)** and **Track B (Video Action-Conflict QA, VidHalluc ACH `shared600`, 3 models)** holding external evidence count (`6` background captions), authentic VideoUFO caption distribution, wrapper formatting, insertion slots, and matched token length constant while varying two structured background regimes:

- **`REAL`** *(reused frozen)*: Query-aligned VideoUFO retrieval (`T7V1` in Track A; `R6_*` in Track B).
- **`SWAP-COH`** *(new)*: Block-local 2-cycle whole-packet cross-query exchange (`pi(pi(i)) == i`), preserving exact whole-packet marginal distribution and within-packet lexical coherence (`0.3158` Track A / `0.2022` Track B).
- **`SWAP-DISP`** *(new)*: Block-local 6-slot dispersed cross-query exchange (6 distinct source-disjoint donors per item via 6 independent per-slot 2-cycle involutions), preserving exact per-slot caption marginals while lowering within-packet lexical coherence (`0.0258` Track A / `0.0169` Track B) with zero duplicate captions.

**Mandatory Governance Boundaries (see `DIRECTION_D_FROZEN_PROTOCOL.json`):**
1. Behavioral text intervention only — **not** direct causal ablation of internal attention mechanisms.
2. `C1`/`J1` (`REAL − SWAP-COH`) measures the incremental behavioral effect of query-aligned retrieval under matched exchange; `C2`/`J2` (`SWAP-COH − SWAP-DISP`) measures coherent vs. dispersed background organization differences; `C3`/`J3` (`SWAP-DISP − single baseline`) measures dispersed-exchange background expansion (**not** a pure length effect).
3. Additive identities (`C1 + C2 + C3 == A7_REAL − A1`; `J1 + J2 + J3 == H2_EREAL`) are checked per-item and overall, and do **not** imply three independent causal mechanisms.
4. Track B evaluates 3 representative models (`Video-LLaMA/EVCap-7B`, `Mistral-Small-3.2-24B-Instruct-2506-FP8`, `Qwen3.5-9B`) excluding ceiling-compressed 27B configs; conclusions are scoped to these frozen cohorts.
5. CIDEr is **not** factual correctness; lexical adoption metrics are auxiliary behavioral proxies with coverage-matched chance baselines.

---

## 2. Block-Stratified Source-Isolated Exchange Architecture (Section 8 Fix)

Unconstrained global 6-slot dispersed swapping connects all items into a single giant connected component (`1` cluster = `100%`), invalidating cluster-independent inference.  
We solve this cleanly by partitioning baseline atomic source components (`source_id`, `negative_source_id`) into **disjoint length-stratified exchange blocks** (`B = 29` blocks of `20–32` in Track B; `B = 134` held-out blocks of `20–30` + `15` isolated `dev300` blocks in Track A):
- **Zero cross-block donor edges** across both `SWAP-COH` and `SWAP-DISP` (`cross_block_design_edges = 0`).
- **Zero giant components** in joint design graphs (`max_component_share = 5.3%` Track B; `1.12%` Track A).
- Primary inference uses **block-clustered Student-$t$ ($df = B-1$) + block cluster bootstrap (`n_boot=2000`) + multi-way CGM sensitivity** over `(exchange_block, auxiliary_cluster_dim)`.

---

## 3. Exact Task Queue, VRAM, and Runtime Budget (Single RTX A6000 48 GB)

| Stage / Task | New Rows | Peak VRAM Est. | Est. Wall Time |
|---|---:|---:|---:|
| `preflight` (CPU: disk, asset SHA-256, 3 real tokenizers, `test_videodatainfo.json` YT check) | `0` | `0 GB` | `~0.03 h` |
| `replay_smoke_gate` (Track A `16` vids `T7V1` + Track B `20×2×3 = 120` rows) | `136` | `42.4 GB` | `~0.12 h` |
| `swap_smoke_gate` (Track A `8×2` vids + Track B `30×8×3 = 720` rows) | `736` | `42.4 GB` | `~0.18 h` |
| `track_b_qwen35_9b` (`8` swap conds × `600`) | `4,800` | `42.4 GB` | `~0.38 h` |
| `track_b_mistral` (`8` swap conds × `600`) | `4,800` | `42.0 GB` | `~0.71 h` |
| `track_b_videollama` (`8` swap conds × `600`) | `4,800` | `22.2 GB` | `~0.91 h` |
| `track_a_swap_coh` (`test2990`, scored on `test2690`) | `2,990` | `18.7 GB` | `~2.28 h` |
| `track_a_swap_disp` (`test2990`, scored on `test2690`) | `2,990` | `18.7 GB` | `~2.28 h` |
| `analyze_and_package` (CPU: official PTB CIDEr, Track A/B stats, validation, SHA-256) | `0` | `0 GB` | `~0.05 h` |
| **TOTAL (Formal + Gates)** | **`20,380` formal (`19,780` scored)** | **`<= 42.4 GB`** | **`~6.9 h`** *(estimate, not hard cap)* |

---

## 4. BN Server Autonomous Execution Commands

```bash
# 1. Clone or pull branch on BN server into isolated deploy directory
git clone -b antigravity/uarcap-direction-d-controlled-exchange https://github.com/Aksnes5/UARCap.git /home/bn/uarcap_direction_d_deploy
cd /home/bn/uarcap_direction_d_deploy

# 2. Optional: install user-level systemd runner + 30-min watchdog timer (does NOT alter system services)
bash research/uarcap_direction_d/scripts/install_direction_d_services.sh

# 3. Run full autonomous gated pipeline under shared /home/bn/videoufo_research/gpu.lock:
#    preflight -> replay_smoke -> swap_smoke -> formal_queue -> analyze_and_package
bash research/uarcap_direction_d/scripts/run_formal_queue.sh
```

**Hard Server Preflight Checks (Must Pass Automatically Before GPU Inference):**
1. All 3 real tokenizers (`vicuna-7b-v1.3`, `Mistral-Small-3.2-24B-Instruct-2506-FP8`, `Qwen3.5-9B`) verified offline with `0` truncated rows and `p95 |Δ tokens| <= 10`.
2. `test_videodatainfo.json` (`2,004` MSR-VTT YouTube clusters) verified for `0` cross-donor YouTube source collisions on Track A. *(If any collision is detected, run `cli.py build-manifests --msrvtt-videodatainfo ...` pre-inference to seal a zero-collision manifest before GPU execution.)*
3. Same-condition historical replay smoke passes (`Track A >= 93.75%` exact string match; `Track B >= 95%` exact answer match and `>= 98%` parse rate across all 3 models).

---

## 5. Remaining Risks & Mitigations

- **Real tokenizer discrepancy:** Local audits used `tiktoken cl100k_base` proxy; real Vicuna/Mistral/Qwen BPE/SentencePiece token counts may shift slightly. *Mitigation:* Server preflight enforces real-tokenizer audit (`p95 <= 10`) and analysis automatically runs the pre-registered strict-length sensitivity subset (`|Δ tok| <= 5`).
- **Track A MSR-VTT YouTube cluster map absent locally:** `test_videodatainfo.json` resides on BN server only. *Mitigation:* Server preflight explicitly checks all `2,690` pairs against `test_videodatainfo.json` and halts with collision count if non-zero.
- **Vocabulary breadth difference (`SWAP-DISP` vs `SWAP-COH`):** Dispersed 6-donor packets span more unique content words than coherent single-donor packets (raising Track A slot-1 chance coverage from `10.34%` to `20.32%`). *Mitigation:* Explicitly disclosed as a structural property of dispersed backgrounds and controlled in `lexical_adoption_diag.py` via size-matched unshown chance baselines.
- **Track B precision on Mistral/Video-LLaMA $J$:** With $n=600$ and `B=29` blocks, planning MDE for $J$ is `~4.5–6.0 pp` on Mistral/Video-LLaMA (vs `~2.7 pp` on Qwen3.5-9B). *Mitigation:* Co-primary arm-level contrasts (`NEU`, `NEG`) and 4-stratum decompositions are pre-registered alongside $J$, and inconclusive CIs will be reported directly as `INCONCLUSIVE`.
