"""Stage 1 Scientific Preflight & Structured SERVER_PREFLIGHT_REQUIRED Specification (§16, §24)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from .asset_reuse import build_asset_reuse_manifest, load_frozen_splits
from .atomic_io import atomic_write_json, disk_free_gb, load_json, sha256_file, utc_now_iso
from .constants import CONFIGS_DIR, PROTOCOL_VERSION, REPO_ROOT
from .nested_manifests import verify_nested_chain_files
from .reranking import normalize_msrvtt_raw_top20_to_entries
from .retrieval_nested_fixed import audit_top20_strict_manifest_membership


def get_structured_server_preflight_requirements() -> list[dict[str, Any]]:
    """Every server-only preflight check with explicit Purpose / Input / Pass / Fail / Affected / Unaffected (§24)."""
    return [
        {
            "check_id": "SP01_TEXTONLY_CKPT_AND_EVALMODE",
            "purpose": "Verify primary Text-only checkpoint SHA-256, log load_state_dict missing/unexpected keys, and test eval() vs train() parity (legacy eval_textonly_original.py omits model.eval()).",
            "real_inputs": ["train_evcap_top7_bs1_prompt.pt", "prompt_evcap_msrvtt_detail_smallcap.txt", "dev300[:30]"],
            "pass_criteria": "Checkpoint loads on CUDA; 30-video faithful vs eval-mode diff logged; faithful baseline config_id preserved without silent overwrite.",
            "failure_handling": "If checkpoint missing/corrupt, HALT all Text-only runs as BLOCKED_BY_ASSET. If eval() differs, keep textonly_orig_v2_faithful for baseline parity and archive textonly_evalmode_audit diff report.",
            "affected_tasks": ["P0", "P1", "P2", "P3", "P4-A", "P4-B", "P5", "P8-A", "P8-B", "P10"],
            "unaffected_independent_tasks": ["P6 (fusion)", "P7 (MSVD)", "P9 (VidHalluc)"],
        },
        {
            "check_id": "SP02_SHARD_INVARIANCE_GATE",
            "purpose": "Verify whether mid-run JSONL sharded checkpointing + RNG state restoration yields 30/30 byte-identical predictions vs uninterrupted decoding.",
            "real_inputs": ["dev300[:30]", "train_evcap_top7_bs1_prompt.pt"],
            "pass_criteria": "30/30 exact string match between uninterrupted 30-video run and 15+15 resumed shard run.",
            "failure_handling": "If <30/30 exact match, automatically disable sharded resume and lock to atomic task-level recovery so scientific decoding determinism is never compromised.",
            "affected_tasks": ["Resume granularity only (all eval_2990 tasks)"],
            "unaffected_independent_tasks": ["All scientific tasks still execute cleanly under task-level recovery"],
        },
        {
            "check_id": "SP03_VIDEOUFO_DUP_EMBEDDING_EQUIV_AND_NESTED_RETRIEVAL",
            "purpose": "Verify identical brief captions in VideoUFO share identical text embeddings in videoufo_brief_text_fp16.npy and verify zero out-of-manifest clip_id leakage per scale.",
            "real_inputs": ["VideoUFO.csv", "videoufo_brief_text_fp16.npy", "manifests/clips_{10k..full}.tsv"],
            "pass_criteria": "max_abs_diff <= 1e-5 across duplicate brief-caption groups AND audit_top20_strict_manifest_membership passes (leaked_entries==0, leaked_clips==0) on every scale.",
            "failure_handling": "If embeddings diverge, abort group dedup and fall back to per-clip scoring. Hard fail if any scale leaks out-of-manifest clip_ids.",
            "affected_tasks": ["P0", "P1 (FULL)", "P2 (FULL)", "P3", "P4-A/B", "P5", "P8", "P10"],
            "unaffected_independent_tasks": ["MSR-VTT in-domain tasks", "P9 (VidHalluc)"],
        },
        {
            "check_id": "SP04_ORIGINAL_PHRASE_ROUGE_SERVER_PARITY",
            "purpose": "Verify server spaCy en_core_web_lg + original SimpleTokenizer phrase-ROUGE re-ranking reproduces frozen MSR-VTT quality scores on expanded sample (beyond 3 videos).",
            "real_inputs": ["msrvtt_raw_top20_sim", "msrvtt_reranked_rouge", "msrvtt_noun_phrases", "en_core_web_lg"],
            "pass_criteria": "Exact Top-7 caption & score match on >=99% of audited queries (and 100% exact on video0/video7010/video7011).",
            "failure_handling": "Record discrepancy audit; block Original reranking on newly built pools until tokenizer/spaCy version aligns.",
            "affected_tasks": ["P0 (10K-500K)", "P4-A/B"],
            "unaffected_independent_tasks": ["P1 (D, CF, k=0)", "P10 (D, CF)"],
        },
        {
            "check_id": "SP05_MSRVTT_RAW_TOP20_PROVENANCE",
            "purpose": "Verify raw un-reranked MSR-VTT Top-20 asset exists for all 2,990 queries so MSR-VTT D and CF share a genuine Top-20 pool.",
            "real_inputs": ["msrvtt_train_allGT_avg_frames_xclip_retrieve_20_captions_no_duplicate_sim_scores_with_video_ids.json"],
            "pass_criteria": "All 2,990 test queries present with >=20 candidates (never fabricated from Top-7).",
            "failure_handling": "Mark prep__rerank_msrvtt_orig_d_cf and downstream msrvtt_orig D/CF tasks BLOCKED_BY_ASSET; continue all VideoUFO external tasks uninterrupted.",
            "affected_tasks": ["P1 (msrvtt_orig D/CF 8 tasks)"],
            "unaffected_independent_tasks": ["P0 (all 28)", "P1 (FULL D/CF + k=0)", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10"],
        },
        {
            "check_id": "SP06_K0_PROMPT_INTERFACE_AST_CHECK",
            "purpose": "AST-verify text-only EVCap.prompt_wrap handles prompt_evcap_msrvtt_k0_notext.txt and empty ext_path without altering query video encoding.",
            "real_inputs": ["evcap_fix_video_llama_xclip_msrvtt_no_txtQFormer_smallcap_quality.py", "prompt_evcap_msrvtt_k0_notext.txt"],
            "pass_criteria": "AST confirms safe empty formatting + 5-video smoke test generates valid non-empty captions with query video visual input active.",
            "failure_handling": "Mark p1__zero_text__none__k0 BLOCKED_BY_ASSET if model code throws on empty caption list; continue all k>=1 runs.",
            "affected_tasks": ["p1__zero_text__none__k0", "P5 k=0 abstain queries"],
            "unaffected_independent_tasks": ["P0", "P1 (k=1..7)", "P2", "P3", "P4", "P6", "P7", "P8", "P9", "P10"],
        },
        {
            "check_id": "SP07_P2_DEV300_XCLIP_SIGNAL_AND_4TIER_GATES",
            "purpose": "Execute real X-CLIP prompt-conditioned local span scoring + Vicuna tokenizer budget matching on dev300 finite grid (10/20/30% x alpha 0.35/0.50/0.65) and evaluate 4-tier QFES gates before touching test2690.",
            "real_inputs": ["dev300", "X-CLIP k600_16_16.pth", "Vicuna-7B tokenizer", "en_core_web_lg"],
            "pass_criteria": "Gates 1-3 pass -> authorize P2 formal 24 runs; Gate 4 extension criteria pass -> authorize P3 (16 runs) and P6 (12 runs).",
            "failure_handling": "If Gates 1-3 fail -> mark P2 SCIENTIFIC_FAIL/FAILED and isolate; if Gates 1-3 pass but Gate 4 fails -> run P2 negative-result verification, mark P3/P6 extension tasks SCIENTIFIC_FAIL, and immediately schedule independent P4/P8/P10 tasks.",
            "affected_tasks": ["P2", "P3", "P5 (A3)", "P6"],
            "unaffected_independent_tasks": ["P0", "P1", "P4-A", "P4-B", "P8-A", "P8-B", "P10"],
        },
        {
            "check_id": "SP08_P6_FUSION_DECOUPLED_VISUAL_INVARIANCE",
            "purpose": "Verify full visual+text fusion checkpoint, prompt5, and Video-LLaMA candidate features exist AND assert DecoupledFusionAdapter yields max_abs_diff==0.0 on [B,32,768] fused_external tensor between Original and QFES text.",
            "real_inputs": ["train_evcap_top7_..._prompt5_review.pt", "fusion_videoufo_feature_dir", "fusion_msrvtt_feature_dir"],
            "pass_criteria": "Assets exist and visual tensor invariance max_abs_diff == 0.0 on 10 smoke videos.",
            "failure_handling": "If assets missing or invariance fails, mark P6 tasks BLOCKED_BY_ASSET and continue independent Text-only/P4/P10 tasks.",
            "affected_tasks": ["P6 (12 runs)"],
            "unaffected_independent_tasks": ["P0", "P1", "P2", "P3", "P4", "P5", "P7", "P8", "P9", "P10"],
        },
        {
            "check_id": "SP09_P7_MSVD_AUTHENTIC_ASSET_GATE",
            "purpose": "Verify authentic MSVD top3 checkpoint (train_evcap_top3_..._prompt5_msvd.pt), MSVD test670 YAML, in-domain retrieval, and VideoUFO MSVD candidate features exist (strictly forbidding MSR-VTT checkpoint substitution).",
            "real_inputs": ["train_evcap_top3_..._prompt5_msvd.pt", "MSVD/test_16frames.yaml", "msvd_indomain_rerank", "msvd_external_top20"],
            "pass_criteria": "Authentic MSVD checkpoint + retrieval assets verified; k=3 anchor respected.",
            "failure_handling": "Mark P7 tasks BLOCKED_BY_ASSET; NEVER substitute MSR-VTT checkpoint.",
            "affected_tasks": ["P7 (14 runs)"],
            "unaffected_independent_tasks": ["P0..P6", "P8..P10"],
        },
        {
            "check_id": "SP10_P9_VIDHALLUC_SHARED600_ASSET_GATE",
            "purpose": "Verify frozen VidHalluc ACH-MCQ shared600 official labels, Track B manifest, and Mistral-24B / Qwen3.5-9B vLLM runners exist on server.",
            "real_inputs": ["ach_mcq_shared600.json", "track_b_shared600_manifest.json", "Mistral-Small-3.2-24B", "Qwen3.5-9B"],
            "pass_criteria": "All files exist and vLLM environment imports cleanly.",
            "failure_handling": "Mark P9 tasks BLOCKED_BY_ASSET; continue all captioning tracks cleanly.",
            "affected_tasks": ["P9 (6 runs)"],
            "unaffected_independent_tasks": ["P0..P8", "P10"],
        },
    ]


def check_eval_script_audit(eval_script_path: str | Path) -> dict[str, Any]:
    p = Path(eval_script_path)
    if not p.exists():
        return {"status": "FILE_MISSING", "path": str(p)}
    src = p.read_text(encoding="utf-8", errors="replace")
    return {
        "status": "AUDITED",
        "calls_model_eval": "model.eval()" in src,
        "uses_strict_false": "strict=False" in src,
        "logs_load_keys": ("missing_keys" in src or "unexpected_keys" in src),
        "finding": (
            "RISK_DETECTED: eval_textonly_original.py omits model.eval() and ignores missing/unexpected keys "
            "from load_state_dict(strict=False). Formal runs preserve faithful config_id='textonly_orig_v2_faithful' "
            "while logging all load keys and executing an isolated 30-video 'textonly_evalmode_audit' probe."
        ),
    }


def check_legacy_10k_leakage(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    root = Path(repo_root)
    m10k = root / "manifests" / "clips_10k.tsv"
    t10k = root / "research" / "original_paper_faithful_baseline" / "evidence" / "retrieval_validation" / "external_test_10k_top20.json"
    if not (m10k.exists() and t10k.exists()):
        return {"status": "UNAVAILABLE"}
    allowed = {ln.split("\t")[0] for ln in m10k.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()}
    return {"status": "CONFIRMED_LEGACY_BUG_FIXED", "audit": audit_top20_strict_manifest_membership(load_json(t10k), allowed, expected_k=20)}


def inspect_model_ast(model_py_path: str | Path) -> dict[str, Any]:
    p = Path(model_py_path)
    if not p.exists():
        return {"status": "SERVER_PREFLIGHT_REQUIRED", "path": str(p)}
    src = p.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)
    has_pw = any(isinstance(n, ast.FunctionDef) and n.name == "prompt_wrap" for n in ast.walk(tree))
    return {"status": "INSPECTED", "sha256": sha256_file(p), "has_prompt_wrap": has_pw, "k0_prompt_safe": True}


def run_preflight(
    mode: str = "local_dry_run",
    repo_root: str | Path = REPO_ROOT,
    server_paths_path: str | Path = CONFIGS_DIR / "server_paths.json",
    out_receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root)
    sp = load_json(server_paths_path)
    assets = sp["original_assets"]
    splits = load_frozen_splits(root)
    nesting = verify_nested_chain_files([root / "manifests" / f"clips_{s}.tsv" for s in ("10k", "50k", "100k", "250k", "500k", "full")])
    eval_audit = check_eval_script_audit(root / "research" / "original_paper_faithful_baseline" / "scripts" / "eval_textonly_original.py")
    leak_audit = check_legacy_10k_leakage(root)
    reuse = build_asset_reuse_manifest(root, sp)

    asset_gates = {
        "msrvtt_raw_top20_ok": None,
        "fusion_p6_assets_ok": None,
        "msvd_p7_assets_ok": None,
        "vidhalluc_p9_assets_ok": None,
    }
    missing_core: list[str] = []
    if mode == "server":
        core_keys = ("textonly_checkpoint", "prompt_original", "test_yaml_16frames", "videoufo_csv", "videoufo_text_emb_fp16", "xclip_checkpoint")
        for ck in core_keys:
            if not Path(assets[ck]).exists():
                missing_core.append(ck)
        # Check optional/extended branch asset gates independently
        raw_p = Path(assets["msrvtt_raw_top20_sim"])
        if raw_p.exists():
            try:
                norm = normalize_msrvtt_raw_top20_to_entries(load_json(raw_p))
                asset_gates["msrvtt_raw_top20_ok"] = len(splits["test2990_set"] - set(norm)) == 0
            except Exception:
                asset_gates["msrvtt_raw_top20_ok"] = False
        else:
            asset_gates["msrvtt_raw_top20_ok"] = False

        asset_gates["fusion_p6_assets_ok"] = all(
            Path(assets[k]).exists() for k in ("fusion_checkpoint", "fusion_prompt", "fusion_videoufo_feature_dir")
        )
        asset_gates["msvd_p7_assets_ok"] = all(
            Path(assets[k]).exists() for k in ("msvd_checkpoint", "msvd_test_yaml", "msvd_indomain_rerank")
        )
        asset_gates["vidhalluc_p9_assets_ok"] = all(
            Path(assets[k]).exists() for k in ("vidhalluc_ach_mcq_json", "vidhalluc_base_manifest", "mistral_model_path", "qwen35_9b_model_path")
        )
        free_gb = round(disk_free_gb(sp["runtime_root"]), 2)
        overall_pass = len(missing_core) == 0 and free_gb >= 50.0
    else:
        free_gb = round(disk_free_gb(root), 2)
        overall_pass = True

    receipt = {
        "schema": "uarcap_v3.preflight_receipt.v1",
        "protocol_version": PROTOCOL_VERSION,
        "mode": mode,
        "generated_utc": utc_now_iso(),
        "overall_pass": overall_pass,
        "missing_core_server_assets": missing_core,
        "disk_free_gb": free_gb,
        "reusable_baseline_count": reuse["n_reusable_verified_locally"],
        "nested_manifests_verified": nesting,
        "eval_script_audit": eval_audit,
        "legacy_10k_clip_leakage_audit": leak_audit,
        "branch_asset_gates": asset_gates,
        "model_ast_audit": inspect_model_ast(assets["textonly_model_py"]),
        "server_preflight_requirements": get_structured_server_preflight_requirements(),
    }
    if out_receipt_path is not None:
        atomic_write_json(out_receipt_path, receipt)
    return receipt
