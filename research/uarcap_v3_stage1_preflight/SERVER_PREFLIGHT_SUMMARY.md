# UARCap V3.0 — Stage 1 Server Preflight Summary (partial: GPU gates deferred)

- Pinned commit: `29ec97deb49b3c355c80f11ad2577b68957b7358` (verified)
- Deploy: `/home/bn/UARCap_v3_repo` (sparse checkout of `research/uarcap_query_guided_selection`)
- Runtime: `/home/bn/uarcap_v3_runtime`
- Date: 2026-12-06 (CST)
- Result: **core_launch_gate_pass = false** — because GPU gates SP01/SP02/SP06 are NOT_RUN.
  CPU/asset gates SP00, SP03, SP04, SP05 PASS. No gate was bypassed or fabricated.

## Gate table

| Gate | Status | Evidence |
|---|---|---|
| SP00 Vicuna tokenizer | **PASS** | Real offline LlamaTokenizer; full prompt 22 → 31 tokens with 1 caption |
| SP01 text-only CKPT + eval parity | **NOT_RUN** | GPU occupied by authorized legacy experiment (18.3 GB); must not force |
| SP02 shard invariance | **NOT_RUN** | Depends on SP01 GPU execution |
| SP03 duplicate embedding + nesting | **PASS** | 5,000 groups, max_abs_diff = 0.0; strict nested 10k⊂50k⊂100k⊂250k⊂500k⊂full |
| SP04 original phrase-ROUGE parity | **PASS** | Real spaCy en_core_web_lg + SimpleTokenizer, **50/50 exact Top-7** |
| SP05 MSR-VTT raw Top-20 | **PASS** | All 2,990 queries with ≥20 candidates |
| SP06 k=0 AST + 5-video smoke | **NOT_RUN** (AST static_ast_compatible=true) | GPU smoke deferred |
| SP07 dev300 X-CLIP/4-tier gates | **DEFERRED_TO_DAG** | X-CLIP checkpoint/repo present; deferred by frozen design |
| SP08 P6 fusion invariance | **DEFERRED_TO_DAG** | Fusion checkpoint/prompt/features present; probe deferred |
| SP09 MSVD authentic assets | **BLOCKED** | `msvd_indomain_rerank` declared path missing (only non-`no_duplicate` variant exists); checkpoint/yaml/query X-CLIP present |
| SP10 VidHalluc shared600 | **BLOCKED** | Missing shared600 manifest/GT and VidHalluc X-CLIP query bank; vLLM (0.29.0) and models found at adapted paths |

Branch launch authorization: core and P0/P1/P4/P8/P10 false (blocked only by NOT_RUN GPU
gates); P6 true (deferred probe); P7/P9 false (missing assets).

## Why GPU gates are NOT_RUN (not FAIL)

An authorized legacy Original-paper expansion experiment is actively running on the
A6000 (18.3 GB used, 99% util). Server rules forbid forcing model loads while another
scientific process occupies the GPU. The reproduction queue is valid and was not
interrupted. A 30-minute systemd check will run the full Stage 1 preflight (SP01/SP02/
SP06) with the shared `gpu.lock` once that queue finishes; the receipt will be replaced
with the full result and re-pushed.

## Real asset audit (see SERVER_ASSET_AUDIT.json)

- Frozen splits verified by SHA-256: test2990 `d826647b…`, test2690 `fce00da1…`,
  dev300 `6caa6eec…`.
- 249 DAG tasks / 221 GPU tasks confirmed; frozen capacity 289.84 h, strictly independent
  181.0 h (129 new eval runs), QFES-conditional 43.09 h.
- Missing assets isolate only P7/P9 branches; independent tasks remain runnable after the
  core GPU gate passes.

## Authorized engineering adaptations (no scientific change)

1. `python_bin_modern_vlm` → `/home/bn/frozen200_venv_20261108/bin/python` (vLLM 0.29.0).
2. Mistral/Qwen3.5-9B model paths → actual `/media/.../xyl/Jnh_rag/models` and
   `/home/bn/uarcap_q2_runtime/models` locations.
3. MSVD GT → `datasets/MSVD/test.caption_coco_format.json` (670 images / 27,763 annotations).
4. VidHalluc v3 eval scripts → existing `v3_clean` scripts.
5. Dedicated preflight venv with spaCy 3.5 + en_core_web_lg to execute SP04 without
   modifying the shared conda environment.

The path diff is saved at `server_paths.path_adaptation.diff`. No QFES formula, adaptive
policy, model inference logic, or scientific gate was changed.

## Statistical risk register

`STATISTICAL_ANALYSIS_PENDING_CORRECTION`: analysis_pipeline test2990 default and CONF_8
evaluation-set best-k selection are registered as pending corrections. No statistical
source was modified; raw predictions/dev300 outputs will be preserved for later CPU-only
statistical repair.

## Next steps

1. When the legacy queue ends: run full SP01/SP02/SP06 GPU probes under `gpu.lock`,
   archive baseline replay audit (faithful vs `model.eval()` and historical same-ID
   comparison), update this receipt and summary, re-push.
2. Resolve SP09/SP10 assets (or keep those branches BLOCKED; do not substitute).
3. Only after core gate PASS and independent review sign-off: start the 208-formal-run
   queue via `start_v3_research.sh`. Not started.

## Preflight execution root note

The pinned repo clone is a blob-filtered sparse checkout. To avoid a long lazy-blob fetch
of the large manifest/results trees, preflight was executed against
`/home/bn/uarcap_v3_preflight_root`, which symlinks the package checkout and the frozen
split/baseline assets. The split SHA-256 values were verified against the frozen expected
values (`test2990 d826647b…`, `test2690 fce00da1…`, `dev300 6caa6eec…`), and the package
source is the pinned checkout. This affects only file materialization, not any check logic
or scientific input.
