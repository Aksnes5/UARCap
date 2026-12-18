# V5 Validity Fixes Changelog (`v5_validity_fixed_v2_20261218`)

> **Base Commit**: `280a951029e0cb40ce2f3f45cd2efb49af9a601f` (includes server-verified Linux `transformers 4.46` `DynamicCache` & X-CLIP `clip`-preload circular-import compatibility fixes on top of `be12c083`).
> **Audit Reference**: `742be12ba6a87d71346bf20351f71d5438e6fa77` (`research/uarcap_v42_v5_critical_audit_20261218/`).
> **Strict P0.6 Boundary**: This branch applies **ONLY** necessary fixes restoring original V5 scientific validity. **ZERO new algorithm changes (`H_risk`, `U-SMI`, `SC-VRR`, `IA-VBG`, `RLOO-Lite`) are mixed into this branch.**

---

## 1. Summary of Validity Fixes Applied

1. **Defect `V5-S1` — Single-String Production `p_after` Tokenization (`u_idf_scorer.py`)**:
   - Replaced split-fragment caption tokenization in `EVCapPromptBuilder.build()` with **single-string tokenization** of `p_after_full = p_after_head + cap_block + p_after_tail`, matching production `evcap_fix_video_llama_xclip_msrvtt_smallcap_quality.py:prompt_wrap` bit-for-bit on the **real `lmsys/vicuna-7b-v1.3` `LlamaTokenizer` (`vocab=32000`)**.
   - Recovers exact `caption_spans` and contiguous `[ret_start, ret_end)` `retrieved_token_mask` via cumulative prefix alignment, cleanly handling SentencePiece boundary punctuation merges (`"lab." + ".\n"` -> `".."` ID `636`, `"..." + "."` -> `"...."`), `k=0,1,3,5,7`, quotes, whitespace, and internal newlines with ZERO unmasked inter-caption newline gaps.

2. **Defect `V5-S2` — `VV-ABG` Gate Boundary & Zero Multi-Hop Suffix Leakage (`vv_abg_torch.py`, `gate3_runner.py`, `gates_runner.py`)**:
   - Changed `VVABGAttentionContext` gating start from `q_abs >= prompt_len - 1` to **`q_abs >= ret_end`** (first token strictly after retrieved captions, covering all suffix tokens `".\nThis video shows\n"` AND all generated tokens while leaving retrieved-caption self-encoding `q_abs < ret_end` untouched).
   - Added **exact zero-init hook short-circuit** (`return None` when no-grad and `token_bias == 0`), guaranteeing `0.0` FP16/BF16/FP32 forward & KV-cache drift with zero SDPA kernel switching.
   - Proven on real multi-layer `LlamaForCausalLM` with `k=5` captions: `-1000.0` suppression produces **`0.0` multi-hop leakage** across both prompt suffix and inter-caption newlines.

3. **Defect `V5-S3` — EVCap Stop Token `end_sym="\n"`, Exact Word-Level Chain-Rule IDF Normalization & Production `search.py:beam_search` Compat (`u_idf_scorer.py`, `vv_abg_torch.py`, `gate3_runner.py`, `gates_runner.py`, `uarcap_next_gen_cli.py`)**:
   - Appends EVCap's true stop token `end_sym="\n"` in a **single** tokenization call (`caption + "\n"` -> trailing `<0x0A>` ID `13` with NO spurious `29871` dummy prefix) in BOTH `UIDFReferenceScorer` and `Gate 3` CE training.
   - Added `TrainingCorpusIDF.word_chain_rule_weights_for_caption()` returning `(token_ids, w_num, w_den)` where `w_num[s_k] = w_W` and `w_den[s_k] = w_W / m_W` so $\sum_k w_{\text{num}} \log P(s_k) / \sum_k w_{\text{den}} = \sum_W w_W \log P(W) / \sum_W w_W$ is **100% invariant** to SentencePiece subword splitting (verified on real Vicuna `volleyball -> ['▁vol', 'ley', 'ball']`).
   - Wired real production `evcap_external/search.py:beam_search` (no KV-cache, growing `[B, prompt+step, H]`) into `vv-abg-compat-check` + added faithful CPU replica + dtype-honest FP16 baseline-calibrated TF-vs-KV parity tolerance (resolving the `0.0234375` FP16 ULP false failure recorded in server snapshot `4120a77e`).

4. **Defect `V5-M1` — Retracted Invalid Monotone-Submodularity Claims (`sc_vrss_torch.py`)**:
   - Removed all claims that the overall `SC-VRSS` greedy heuristic (`-w_red * max_j sim`) is monotone submodular or has a `(1 - 1/e)` guarantee.

5. **Server Linux Compatibility Preserved (`280a9510`) + Cross-Platform Pytest Fix**:
   - Preserved `import clip as _xclip_clip_pkg` preload in `server_loaders.py` and HF `transformers 4.46` `DynamicCache.from_legacy_cache` conversion in `u_idf_scorer.py`.
   - Fixed the environment-dependent `gate0_ready` assertion in `test_pytorch_models_and_gates.py` so 100% of unit tests pass identically on BOTH Windows and Linux A6000 server.

---

## 2. Protocol, Version & Cache Invalidation (`P0.7`)

Because prompt tokenization, target stop-token supervision, subword IDF denominator, and `VV-ABG` gate boundaries changed, **ALL pre-fix V5 caches and checkpoints from `be12c083` / `280a9510` are STRICTLY INCOMPATIBLE and MUST NOT be reused**:

- **Protocol Lock Schema**: `uarcap_next_gen_protocol_lock_v2_validity_fixed` (strictly rejects `v1`)
- **Validity Revision**: `v5_validity_fixed_v2_20261218`
- **Cache Compat Salt**: `v5_validity_fixed_v2_single_p_after_word_chain_eos_ret_end`
- **U-IDF Cache Schema**: `u_idf_cache_v2_validity_fixed` (embedded into both cache key AND JSON payload; stale v1 entries are ignored and recomputed)
- **Gate 2 / Gate 3 Caches & Checkpoints**: `teacher_cache`, `arm_meta`, `eval_cache`, `slate_gen_cache`, `vv_abg_training_state.pt`, `vv_abg_final.pt`, and all Gate 0–3 receipts now enforce matching `protocol_revision` + `cache_compat_salt`.
