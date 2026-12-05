"""Production server pipeline & CPU E2E mock runner for Direction D Extension Task E2 (REAL-DISP).

Critical BN Server Concurrency & CLI Contracts:
  1. Track A (`eval_evcap` via `uarcap_direction_d.track_a_adapter`) does NOT acquire
     `/home/bn/videoufo_research/gpu.lock` internally -> we wrap Track A GPU subprocesses
     with `flock /home/bn/videoufo_research/gpu.lock ...`.
  2. Track B (`run_vidhalluc_mcq_*_clean.py`) DOES acquire `/home/bn/videoufo_research/gpu.lock`
     internally -> NEVER wrap Track B subprocesses in an outer `flock gpu.lock` (avoids
     nested `GPULockBusyError`!).
  3. Exact 5-model Track B CLI parity:
     - `videollama`: `videollama2` python + `run_vidhalluc_mcq_videollama_clean.py`
     - `mistral`: `python_modern` + `run_vidhalluc_mcq_mistral_clean.py --num-frames 16 --max-model-len 32768`
     - `qwen35_9b`: `python_modern` + `run_vidhalluc_mcq_qwen_clean.py --num-frames 16 --max-model-len 32768 --quantization ""`
     - `qwen35_27b` & `qwen38`: `python_modern` + `run_vidhalluc_mcq_qwen_clean.py --num-frames 16 --max-model-len 32768`
       (MUST OMIT `--quantization ""` so vLLM auto-detects FP8!)
  4. Per-task failure isolation: failure in any single Track B model logs a FAILED receipt
     and continues remaining models without aborting prior or remaining work.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from uarcap_direction_d.historical_loader import verify_track_a_swap_visual_input_contract
from uarcap_direction_d.io_utils import (
    atomic_write_json,
    atomic_write_jsonl,
    read_json,
    read_jsonl,
    resolve_git_sha,
    sha256_file,
    utcnow,
)
from uarcap_direction_d.protocol import TOKEN_PREFLIGHT_MAX_P95_DIFF, TRACK_B_MODEL_IDS
from uarcap_direction_d.replay_equivalence_gate import verify_track_a_visual_trace_parity
from uarcap_direction_d.tokenizer_audit import (
    TRACK_A_EVCAP_PROMPT_TEMPLATE,
    _dist_summary,
    build_server_tokenizers_or_local_proxy,
    render_track_b_prompt_for_model,
)
from uarcap_direction_d.validator import validate_track_a_predictions

from .full_queue_orchestrator import (
    REQUIRED_HISTORICAL_SHA_KEYS,
    _is_hex40,
    _is_hex64,
    prepare_safe_resume_or_attempt,
    promote_validated_attempt,
    set_active_stage,
)
from .protocol_ext import (
    COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
    COMPLETED_E2_VERIFIED_SHA256,
    EXT_EXPECTED_REAL_BACKEND_MODES,
    EXT_MODEL_CONTEXT_LIMITS,
    EXT_MODEL_VISUAL_EMBED_TOKENS_EST,
    EXT_TRACK_B_MODEL_IDS,
    ORIGINAL_D_FROZEN_GIT_SHA,
    TRACK_B_HISTORICAL_CONDITIONS,
    TRACK_B_SWAP_CONDITIONS,
)
from .stats_extension import (
    TRACK_B_ALL5_MODELS,
    analyze_track_a_real_disp_extension,
    analyze_track_b_real_disp_extension,
)
from .track_a_ext_adapter import PROGRESS_FILENAME, build_ext_track_a_subprocess_cmd
from .two_27b_pipeline import (
    build_ext_track_b_command,
    sha256_lf_file,
    validate_ext_track_b_predictions,
)

REAL_DISP_TRACK_B_CONDITIONS: tuple[str, ...] = (
    "REAL_DISP_NEU_TOP1",
    "REAL_DISP_NEG_TOP1",
    "REAL_DISP_NEU_TOP7",
    "REAL_DISP_NEG_TOP7",
)

# Explicit mapping from internal statistical arm key -> authentic `run_receipt.json["arm"]` value.
# Original Direction D formal receipts (`a47c2518`) record `track_a_swap_coh` / `track_a_swap_disp`,
# whereas Extension Track A formal receipts strictly record `A7_REAL_DISP`.
TRACK_A_FORMAL_RECEIPT_ARM_MAP: dict[str, str] = {
    "A3_SWAP_COH": "track_a_swap_coh",
    "A4_SWAP_DISP": "track_a_swap_disp",
    "A7_REAL_DISP": "A7_REAL_DISP",
}

ALL5_MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "videollama": 2048,
    "mistral": 32768,
    "qwen35_9b": 32768,
    "qwen35_27b": EXT_MODEL_CONTEXT_LIMITS["qwen35_27b"],
    "qwen38": EXT_MODEL_CONTEXT_LIMITS["qwen38"],
}

ALL5_VISUAL_TOKENS_EST: dict[str, int] = {
    "videollama": 64,
    "mistral": 4096,
    "qwen35_9b": 4096,
    "qwen35_27b": EXT_MODEL_VISUAL_EMBED_TOKENS_EST["qwen35_27b"],
    "qwen38": EXT_MODEL_VISUAL_EMBED_TOKENS_EST["qwen38"],
}


def verify_extension_manifest_checksums(ext_root: Path) -> dict[str, Any]:
    """Verify LF-normalized SHA-256 checksums of all 6 frozen REAL-DISP manifests."""
    sums_p = ext_root / "manifests" / "EXTENSION_MANIFEST_SHA256SUMS.txt"
    if not sums_p.exists():
        return {"passed": False, "n_checked": 0, "mismatches": ["MISSING_EXTENSION_MANIFEST_SHA256SUMS"]}
    mismatches: list[str] = []
    checked: dict[str, str] = {}
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp, name = line.split("  ", 1)
        p = ext_root / "manifests" / name.strip()
        if not p.exists():
            mismatches.append(f"MISSING:{name.strip()}")
            continue
        obs = sha256_lf_file(p)
        checked[name.strip()] = obs
        if obs.lower() != exp.lower():
            mismatches.append(f"MISMATCH:{name.strip()}")
    return {
        "passed": len(mismatches) == 0 and len(checked) >= 6,
        "n_checked": len(checked),
        "checked": checked,
        "mismatches": mismatches,
    }


def _verify_direction_d_manifest_checksums(d_man_dir: Path) -> dict[str, Any]:
    """Verify LF-normalized SHA-256 checksums of frozen original Direction D manifests.

    Note: entries inside `manifests/DIRECTION_D_MANIFEST_SHA256SUMS.txt` are relative to
    `direction_d_readonly_root` (`d_man_dir.parent`), e.g. `DIRECTION_D_FROZEN_PROTOCOL.json`
    and `manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl`.
    """
    d_man_dir = Path(d_man_dir)
    base_dir = d_man_dir.parent
    sums_p = d_man_dir / "DIRECTION_D_MANIFEST_SHA256SUMS.txt"
    if not sums_p.exists():
        return {"passed": False, "n_checked": 0, "mismatches": ["MISSING_DIRECTION_D_MANIFEST_SHA256SUMS"]}
    mismatches: list[str] = []
    checked: dict[str, str] = {}
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            mismatches.append(f"MALFORMED_LINE:{line[:40]}")
            continue
        exp, name = parts[0].strip(), parts[1].strip()
        p = base_dir / name
        if not p.exists():
            mismatches.append(f"MISSING:{name}")
            continue
        obs = sha256_lf_file(p)
        checked[name] = obs
        if obs.lower() != exp.lower():
            mismatches.append(f"MISMATCH:{name}")
    return {
        "passed": len(mismatches) == 0 and len(checked) > 0,
        "n_checked": len(checked),
        "checked": checked,
        "mismatches": mismatches,
    }


def _file_sha256_variants(path: Path) -> set[str]:
    """Return both raw and LF-normalized SHA-256 hex digests for cross-platform frozen JSON checks."""
    return {sha256_file(path).lower(), sha256_lf_file(path).lower()}


def validate_ext_track_a_formal_predictions(
    pred_path: Path | str,
    *,
    expected_keys: set[str],
    receipt_path: Path | str,
    expected_arm: str = "A7_REAL_DISP",
    expected_git_sha: str,
    expected_ext_cap_path: Path | str | None = None,
    expected_ext_sims_path: Path | str | None = None,
    require_sims_sha256: bool = True,
    expected_text_topn: int = 7,
    expected_visual_topn: int = 1,
    expected_smoke_limit: int = 0,
) -> dict[str, Any]:
    """Strict formal Track A validator binding prediction file contents directly to run_receipt.json (P0-1).

    Wraps original `validate_track_a_predictions` without modifying `research/uarcap_direction_d/validator.py`,
    enforcing exact prediction_sha256, arm, text_topn=7, visual_topn=1, smoke_limit=0, n_rows_written=2990,
    source_git_sha, ext_path_sha256 (CAP), and sim_scores_path_sha256 (SIMS).
    """
    pred_p = Path(pred_path)
    rec_p = Path(receipt_path)
    base = validate_track_a_predictions(
        pred_p,
        expected_keys=expected_keys,
        require_real_backend=True,
        receipt_path=rec_p,
        expected_git_sha=expected_git_sha,
    )
    errors: list[str] = list(base.get("errors", []))
    if not _is_hex40(expected_git_sha):
        errors.append(f"INVALID_EXPECTED_GIT_SHA:{expected_git_sha}")

    if not rec_p.exists():
        if not any(e.startswith("MISSING_RECEIPT:") for e in errors):
            errors.append(f"MISSING_RECEIPT:{rec_p}")
        return {**base, "passed": False, "errors": errors, "receipt_binding_checked": False}

    try:
        rc = read_json(rec_p)
    except Exception as exc:
        errors.append(f"UNREADABLE_RECEIPT:{exc}")
        return {**base, "passed": False, "errors": errors, "receipt_binding_checked": False}

    # 1. Exact prediction file SHA-256 == receipt prediction_sha256 (prevents content drift under old receipt!)
    rec_pred_sha = rc.get("prediction_sha256")
    if not _is_hex64(rec_pred_sha):
        errors.append(f"MISSING_OR_INVALID_RECEIPT_PREDICTION_SHA256:{rec_pred_sha}")
    elif pred_p.exists():
        obs_pred_sha = sha256_file(pred_p).lower()
        if obs_pred_sha != str(rec_pred_sha).lower():
            errors.append(f"PREDICTION_SHA256_MISMATCH_VS_RECEIPT:{obs_pred_sha}!={rec_pred_sha}")

    # 2. Strict receipt metadata contract
    if str(rc.get("arm", "")) != expected_arm:
        errors.append(f"RECEIPT_ARM_MISMATCH:{rc.get('arm')}!={expected_arm}")
    if int(rc.get("text_topn", -1)) != int(expected_text_topn):
        errors.append(f"RECEIPT_TEXT_TOPN_MISMATCH:{rc.get('text_topn')}!={expected_text_topn}")
    if int(rc.get("visual_topn", -1)) != int(expected_visual_topn):
        errors.append(f"RECEIPT_VISUAL_TOPN_MISMATCH:{rc.get('visual_topn')}!={expected_visual_topn}")
    if int(rc.get("smoke_limit", -1)) != int(expected_smoke_limit):
        errors.append(f"RECEIPT_SMOKE_LIMIT_MISMATCH:{rc.get('smoke_limit')}!={expected_smoke_limit}")
    if int(rc.get("n_rows_written", -1)) != len(expected_keys):
        errors.append(f"RECEIPT_N_ROWS_WRITTEN_MISMATCH:{rc.get('n_rows_written')}!={len(expected_keys)}")
    rec_git = str(rc.get("source_git_sha", ""))
    if not _is_hex40(rec_git) or (_is_hex40(expected_git_sha) and rec_git.lower() != expected_git_sha.lower()):
        if not any("GIT_SHA" in e for e in errors):
            errors.append(f"RECEIPT_GIT_SHA_MISMATCH:{rec_git}!={expected_git_sha}")

    # 3. Frozen CAP & SIMS input file SHA-256 bindings
    if expected_ext_cap_path is not None:
        cap_p = Path(expected_ext_cap_path)
        rec_cap_sha = rc.get("ext_path_sha256")
        if not _is_hex64(rec_cap_sha):
            errors.append(f"MISSING_OR_INVALID_RECEIPT_EXT_PATH_SHA256:{rec_cap_sha}")
        elif not cap_p.exists():
            errors.append(f"MISSING_FROZEN_CAP_FILE:{cap_p}")
        elif str(rec_cap_sha).lower() not in _file_sha256_variants(cap_p):
            errors.append(f"RECEIPT_EXT_PATH_SHA256_MISMATCH:{rec_cap_sha}")

    if require_sims_sha256:
        rec_sims_sha = rc.get("sim_scores_path_sha256")
        if not _is_hex64(rec_sims_sha):
            errors.append(f"MISSING_OR_INVALID_RECEIPT_SIMS_SHA256:{rec_sims_sha}")
        elif expected_ext_sims_path is not None:
            sims_p = Path(expected_ext_sims_path)
            if not sims_p.exists():
                errors.append(f"MISSING_FROZEN_SIMS_FILE:{sims_p}")
            elif str(rec_sims_sha).lower() not in _file_sha256_variants(sims_p):
                errors.append(f"RECEIPT_SIMS_SHA256_MISMATCH:{rec_sims_sha}")

    return {
        **base,
        "passed": len(errors) == 0,
        "errors": errors,
        "receipt_binding_checked": True,
        "expected_arm": expected_arm,
        "expected_git_sha": expected_git_sha,
    }


def build_ext_track_b_real_disp_command(
    *,
    model_key: str,
    bn_paths: dict[str, Any],
    manifest_path: Path | str,
    out_dir: Path | str,
    resolved_git_sha: str,
    conditions: tuple[str, ...] | list[str] = REAL_DISP_TRACK_B_CONDITIONS,
) -> list[str]:
    """Build exact Track B subprocess argv for any of the 5 models without outer gpu.lock."""
    return build_ext_track_b_command(
        model_key=model_key,
        bn_paths=bn_paths,
        manifest_path=manifest_path,
        conditions=list(conditions),
        out_dir=out_dir,
        resolved_git_sha=resolved_git_sha,
    )


def build_ext_track_a_real_disp_command(
    *,
    bn_paths: dict[str, Any],
    ext_cap_path: Path | str,
    ext_sims_path: Path | str,
    task_out_dir: Path | str,
    arm_name: str = "A7_REAL_DISP",
    expected_video_ids_file: Path | str | None = None,
    smoke_limit: int = 0,
    record_visual_trace: bool = False,
    source_git_sha: str | None = None,
    wrap_flock_gpu_lock: bool = True,
) -> list[str]:
    """Build exact EVCap Track A subprocess argv (`visual_topn=1`, `text_topn=7`) using the isolated
    extension launcher (`track_a_ext_adapter`) that emits atomic per-sample progress receipts, optionally
    wrapped in `flock gpu.lock`.
    """
    inner = build_ext_track_a_subprocess_cmd(
        python_videollama=bn_paths["python_videollama"],
        evcap_work_dir=bn_paths["evcap_work_dir"],
        eval_script=bn_paths["evcap_eval_script"],
        canonical_checkpoint=bn_paths["evcap_checkpoint"],
        task_out_dir=task_out_dir,
        arm_name=arm_name,
        text_topn=7,
        visual_topn=1,
        test_yaml=bn_paths["msrvtt_test_yaml"],
        ext_path=str(ext_cap_path),
        sim_scores_path=str(ext_sims_path),
        video_feature_dir=bn_paths["video_feature_dir"],
        prompt_path=bn_paths["evcap_prompt_path"],
        llm_model=bn_paths["vicuna_dir"],
        torch_home=bn_paths["torch_home"],
        hf_cache=bn_paths["hf_cache"],
        smoke_limit=int(smoke_limit or 0),
        expected_video_ids_file=expected_video_ids_file,
        record_visual_trace=bool(record_visual_trace),
        source_git_sha=source_git_sha,
    )
    if wrap_flock_gpu_lock and bn_paths.get("shared_gpu_lock"):
        return ["flock", str(bn_paths["shared_gpu_lock"])] + inner
    return inner


def audit_e2_track_a_tokenization(
    ext_real_cap: dict[str, Any],
    ext_rd_cap: dict[str, Any],
    heldout_keys: list[str],
    vicuna_tok_fn,
    vicuna_tok_label: str,
    is_real_tokenizer: bool,
) -> dict[str, Any]:
    """Verify Track A REAL-DISP exact Vicuna full-prompt token length diff and zero truncation."""
    diffs: list[int] = []
    eff_totals: list[int] = []
    truncated = 0
    for k in heldout_keys:
        p_real = TRACK_A_EVCAP_PROMPT_TEMPLATE.format(captions="\n".join(ext_real_cap[k][0]))
        p_rd = TRACK_A_EVCAP_PROMPT_TEMPLATE.format(captions="\n".join(ext_rd_cap[k][0]))
        t_real = int(vicuna_tok_fn(p_real))
        t_rd = int(vicuna_tok_fn(p_rd))
        diffs.append(abs(t_rd - t_real))
        eff = t_rd + 64
        eff_totals.append(eff)
        if eff >= 2048:
            truncated += 1
    d_sum = _dist_summary(diffs)
    passed = (truncated == 0) and (d_sum.get("p95", 999) <= TOKEN_PREFLIGHT_MAX_P95_DIFF)
    return {
        "tokenizer_label": vicuna_tok_label,
        "is_real_tokenizer": is_real_tokenizer,
        "n_heldout_videos": len(heldout_keys),
        "truncated_rows": truncated,
        "abs_delta_tokens_vs_real": d_sum,
        "effective_total_tokens_incl_64vis": _dist_summary(eff_totals),
        "preflight_token_gate_pass": passed,
    }


def audit_e2_track_b_tokenization(
    items: list[dict[str, Any]],
    tokenizers: dict[str, tuple[Any, str, bool]],
) -> dict[str, Any]:
    """Audit all 5 Track B models on REAL_DISP vs R6 exact prompts, cue positions, and zero truncation."""
    per_model: dict[str, Any] = {}
    all_ok = True
    for mkey, (tok_fn, tok_label, is_real) in tokenizers.items():
        ctx_limit = ALL5_MODEL_CONTEXT_LIMITS.get(mkey, 32768)
        vis_toks = ALL5_VISUAL_TOKENS_EST.get(mkey, 4096)
        truncated = 0
        cue_failures = 0
        ev_toks: dict[str, list[int]] = {}
        full_toks: dict[str, list[int]] = {}
        for cond in (
            "R6_NEU_TOP1",
            "R6_NEG_TOP1",
            "R6_NEU_TOP7",
            "R6_NEG_TOP7",
            "REAL_DISP_NEU_TOP1",
            "REAL_DISP_NEG_TOP1",
            "REAL_DISP_NEU_TOP7",
            "REAL_DISP_NEG_TOP7",
        ):
            el, fl = [], []
            for it in items:
                prompt, ev, cue_sent, conts = render_track_b_prompt_for_model(it, cond, mkey)
                ft = int(tok_fn(prompt))
                mc = max((int(tok_fn(c)) for c in conts), default=0)
                if ft + vis_toks + mc >= ctx_limit:
                    truncated += 1
                if prompt.find(cue_sent) < 0:
                    cue_failures += 1
                el.append(int(tok_fn(ev)))
                fl.append(ft)
            ev_toks[cond] = el
            full_toks[cond] = fl

        paired: dict[str, Any] = {}
        model_ok = (truncated == 0 and cue_failures == 0)
        for pol in ("NEU", "NEG"):
            for slot in ("TOP1", "TOP7"):
                rc = f"R6_{pol}_{slot}"
                dc = f"REAL_DISP_{pol}_{slot}"
                ed = _dist_summary([abs(a - b) for a, b in zip(ev_toks[rc], ev_toks[dc])])
                fd = _dist_summary([abs(a - b) for a, b in zip(full_toks[rc], full_toks[dc])])
                if ed.get("p95", 999) > TOKEN_PREFLIGHT_MAX_P95_DIFF or fd.get("p95", 999) > TOKEN_PREFLIGHT_MAX_P95_DIFF:
                    model_ok = False
                paired[f"{rc}_vs_{dc}"] = {"evidence_abs_delta_tokens": ed, "full_prompt_abs_delta_tokens": fd}
        if not model_ok:
            all_ok = False
        per_model[mkey] = {
            "tokenizer_label": tok_label,
            "is_real_tokenizer": is_real,
            "context_window_limit": ctx_limit,
            "truncated_rows": truncated,
            "cue_lookup_failures": cue_failures,
            "paired_real_vs_real_disp_diffs": paired,
            "model_gate_pass": model_ok,
        }
    return {"preflight_token_gate_pass": all_ok, "per_model": per_model}


def run_e2_preflight(
    *,
    ext_root: Path,
    config_path: Path,
    runtime_root: Path,
    d7_cap_override: Path | None = None,
    d7_sims_override: Path | None = None,
    dev300_path_override: Path | None = None,
    allow_proxy_tokenizer: bool = False,
) -> dict[str, Any]:
    """Complete pre-inference gate for Task E2 (Track A + Track B)."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    gates_dir = runtime_root / "gates"
    gates_dir.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(str(runtime_root if runtime_root.exists() else Path.cwd()))
    free_gb = round(usage.free / (1024 ** 3), 2)
    disk_ok = free_gb >= float(cfg["guards"]["min_free_disk_gb"])

    man_sha = verify_extension_manifest_checksums(ext_root)

    # Load real tokenizers (or local proxy only in unit tests)
    model_dirs = {
        "videollama": bn["vicuna_dir"],
        "mistral": bn["model_paths"]["mistral"],
        "qwen35_9b": bn["model_paths"]["qwen35_9b"],
        "qwen35_27b": bn["model_paths"]["qwen35_27b"],
        "qwen38": bn["model_paths"]["qwen38"],
    }
    toks = build_server_tokenizers_or_local_proxy(model_dirs, require_real=not allow_proxy_tokenizer)

    # Track A slot-1 visual contract & Vicuna tokenizer gate
    d7_cap_p = d7_cap_override or Path(bn["external_test_d7_cap"])
    d7_sims_p = d7_sims_override or Path(bn["external_test_d7_sims"])
    ext_real_cap = read_json(d7_cap_p)
    ext_real_sims = read_json(d7_sims_p)
    ext_rd_cap = read_json(ext_root / "manifests" / "TRACK_A_REAL_DISP_2990_CAP.json")
    ext_rd_sims = read_json(ext_root / "manifests" / "TRACK_A_REAL_DISP_2990_SIMS.json")

    ta_visual_contract = verify_track_a_swap_visual_input_contract(
        ext_real_cap, ext_real_sims, ext_rd_cap, ext_rd_sims, arm_name="A7_REAL_DISP"
    )
    dev300_p = dev300_path_override or (
        Path(bn["direction_d_readonly_root"]) / "manifests" / "dev300_queries.txt"
    )
    dev300 = {x.strip() for x in dev300_p.read_text(encoding="utf-8").splitlines() if x.strip()}
    heldout_keys = [k for k in sorted(ext_real_cap.keys()) if Path(k).stem not in dev300]

    ta_tok = audit_e2_track_a_tokenization(
        ext_real_cap, ext_rd_cap, heldout_keys, toks["videollama"][0], toks["videollama"][1], toks["videollama"][2]
    )

    # Track B 5-model tokenizer gate
    tb_items = read_jsonl(ext_root / "manifests" / "EREAL_REAL_DISP_600_MANIFEST.jsonl")
    tb_tok = audit_e2_track_b_tokenization(tb_items, toks)

    passed = (
        disk_ok
        and man_sha["passed"]
        and ta_visual_contract["passed"]
        and ta_tok["preflight_token_gate_pass"]
        and tb_tok["preflight_token_gate_pass"]
    )
    receipt = {
        "schema": "uarcap_direction_d_extension.e2_preflight_receipt.v1",
        "generated_at_utc": utcnow(),
        "git_sha": resolve_git_sha(ext_root),
        "free_disk_gb": free_gb,
        "disk_ok": disk_ok,
        "manifest_checksums": man_sha,
        "track_a_visual_input_contract": ta_visual_contract,
        "track_a_tokenization": ta_tok,
        "track_b_tokenization": tb_tok,
        "overall_passed": passed,
    }
    atomic_write_json(gates_dir / "E2_PREFLIGHT_RECEIPT.json", receipt)
    return receipt


def _assert_e2_preflight_passed(runtime_root: Path) -> dict[str, Any]:
    """Hard gate check: refuse to launch any E2 smoke or formal inference unless E2 preflight passed."""
    pre_p = Path(runtime_root) / "gates" / "E2_PREFLIGHT_RECEIPT.json"
    if not pre_p.exists():
        raise RuntimeError(f"E2_GATE_BLOCKED_MISSING_PREFLIGHT_RECEIPT:{pre_p}")
    rec = read_json(pre_p)
    if not rec.get("overall_passed"):
        raise RuntimeError(f"E2_GATE_BLOCKED_PREFLIGHT_NOT_PASSED:{rec}")
    return rec


def _run_cmd(
    cmd: list[str],
    cwd: Path,
    log_path: Path,
    env_extra: dict[str, str] | None = None,
    *,
    full_state: dict[str, Any] | None = None,
    full_state_path: Path | None = None,
    stage_id: str | None = None,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n[{utcnow()}] EXEC: {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
        if full_state is not None and full_state_path is not None:
            full_state["child_pid"] = proc.pid
            if stage_id and stage_id in full_state.get("stages", {}):
                full_state["stages"][stage_id]["pid"] = proc.pid
            full_state["updated_utc"] = utcnow()
            atomic_write_json(full_state_path, full_state)
        rc = proc.wait()
        if full_state is not None and full_state_path is not None:
            full_state["child_pid"] = None
            if stage_id and stage_id in full_state.get("stages", {}):
                full_state["stages"][stage_id]["pid"] = None
            full_state["updated_utc"] = utcnow()
            atomic_write_json(full_state_path, full_state)
    if rc != 0:
        raise RuntimeError(f"Subprocess failed with exit code {rc}; see {log_path}")


def _validate_track_a_smoke_dir(
    smoke_dir: Path,
    *,
    expected_arm_name: str,
    expected_video_ids: list[str],
    expected_ext_path_sha256: str | None = None,
    expected_git_sha: str | None = None,
) -> dict[str, Any]:
    """Strictly validate a Track A smoke-8 directory (P1-1: never rely on mere existence of visual_trace.jsonl)."""
    smoke_dir = Path(smoke_dir)
    reasons: list[str] = []
    trace_p = smoke_dir / "visual_trace.jsonl"
    receipt_p = smoke_dir / "run_receipt.json"
    expected_n = len(expected_video_ids)
    n_trace_rows = 0

    # 1. visual_trace.jsonl strict validation
    if not trace_p.exists():
        reasons.append("MISSING_VISUAL_TRACE")
    else:
        try:
            trows = read_jsonl(trace_p)
            n_trace_rows = len(trows)
            if n_trace_rows != expected_n:
                reasons.append(f"VISUAL_TRACE_COUNT_MISMATCH:{n_trace_rows}!={expected_n}")
            got_ids = [str(r.get("image_name", "")) for r in trows if isinstance(r, dict)]
            if got_ids != expected_video_ids:
                reasons.append("VISUAL_TRACE_VIDEO_IDS_MISMATCH")
            for idx, r in enumerate(trows):
                if not isinstance(r, dict):
                    reasons.append(f"VISUAL_TRACE_NON_DICT_ROW:{idx}")
                    break
                if int(r.get("visual_topn", -1)) != 1:
                    reasons.append(f"VISUAL_TRACE_BAD_VISUAL_TOPN:{idx}")
                    break
                digest = str(r.get("fused_external_sha256", ""))
                if len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest):
                    reasons.append(f"VISUAL_TRACE_INVALID_SHA256:{idx}")
                    break
                if not str(r.get("slot1_caption", "")).strip():
                    reasons.append(f"VISUAL_TRACE_EMPTY_SLOT1_CAPTION:{idx}")
                    break
                if r.get("is_synthetic_mock") is True or "MOCK" in str(r.get("backend_mode", "")).upper():
                    reasons.append(f"VISUAL_TRACE_MOCK_CONTAMINATION:{idx}")
                    break
        except Exception as exc:
            reasons.append(f"VISUAL_TRACE_PARSE_ERROR:{exc}")

    # 2. run_receipt.json strict validation
    receipt_data: dict[str, Any] | None = None
    if not receipt_p.exists():
        reasons.append("MISSING_RUN_RECEIPT")
    else:
        try:
            receipt_data = read_json(receipt_p)
            if receipt_data.get("backend_mode") != "EVCAP_VIDEOLLAMA_GPU_REAL":
                reasons.append(f"INVALID_RECEIPT_BACKEND:{receipt_data.get('backend_mode')}")
            if receipt_data.get("is_synthetic_mock") is True:
                reasons.append("RECEIPT_MARKED_SYNTHETIC_MOCK")
            if str(receipt_data.get("arm", "")) != expected_arm_name:
                reasons.append(f"RECEIPT_ARM_MISMATCH:{receipt_data.get('arm')}!={expected_arm_name}")
            if int(receipt_data.get("visual_topn", -1)) != 1:
                reasons.append(f"RECEIPT_VISUAL_TOPN_MISMATCH:{receipt_data.get('visual_topn')}")
            if int(receipt_data.get("text_topn", -1)) != 7:
                reasons.append(f"RECEIPT_TEXT_TOPN_MISMATCH:{receipt_data.get('text_topn')}")
            if int(receipt_data.get("smoke_limit", -1)) != expected_n:
                reasons.append(f"RECEIPT_SMOKE_LIMIT_MISMATCH:{receipt_data.get('smoke_limit')}!={expected_n}")
            if int(receipt_data.get("n_rows_written", -1)) != expected_n:
                reasons.append(f"RECEIPT_ROWS_WRITTEN_MISMATCH:{receipt_data.get('n_rows_written')}!={expected_n}")
            if int(receipt_data.get("visual_trace_rows", -1)) != expected_n:
                reasons.append(f"RECEIPT_TRACE_ROWS_MISMATCH:{receipt_data.get('visual_trace_rows')}!={expected_n}")
            if expected_git_sha and str(receipt_data.get("source_git_sha", "")).lower() != expected_git_sha.lower():
                reasons.append("RECEIPT_GIT_SHA_MISMATCH")
            if expected_ext_path_sha256:
                rec_ext_sha = str(receipt_data.get("ext_path_sha256", "")).lower()
                if rec_ext_sha != expected_ext_path_sha256.lower():
                    reasons.append("RECEIPT_EXT_PATH_SHA256_MISMATCH")
        except Exception as exc:
            reasons.append(f"RUN_RECEIPT_PARSE_ERROR:{exc}")

    # 3. Generated captions JSON strict validation
    pred_p: Path | None = None
    top_pred = smoke_dir / "generated_captions.json"
    if top_pred.exists():
        pred_p = top_pred
    else:
        eval_cands = sorted((smoke_dir / "eval_out").glob("*generated_captions.json")) if (smoke_dir / "eval_out").exists() else []
        if len(eval_cands) == 1:
            pred_p = eval_cands[0]

    pred_val: dict[str, Any] | None = None
    if pred_p is None or not pred_p.exists():
        reasons.append("MISSING_GENERATED_CAPTIONS_JSON")
    else:
        try:
            pred_val = validate_track_a_predictions(
                pred_p,
                expected_keys=set(expected_video_ids),
                require_real_backend=True,
                receipt_path=receipt_p,
                expected_git_sha=expected_git_sha,
            )
            if not pred_val["passed"]:
                reasons.append(f"GENERATED_CAPTIONS_INVALID:{pred_val.get('errors')}")
            if receipt_data and receipt_data.get("prediction_sha256"):
                obs_sha = sha256_file(pred_p)
                if obs_sha.lower() != str(receipt_data["prediction_sha256"]).lower():
                    reasons.append("PREDICTION_SHA256_MISMATCH_VS_RECEIPT")
        except Exception as exc:
            reasons.append(f"GENERATED_CAPTIONS_PARSE_ERROR:{exc}")

    return {
        "passed": len(reasons) == 0,
        "smoke_dir": str(smoke_dir),
        "expected_arm_name": expected_arm_name,
        "n_trace_rows": n_trace_rows,
        "pred_file": str(pred_p) if pred_p else None,
        "pred_validation": pred_val,
        "reasons": reasons,
    }


def _archive_invalid_smoke_dir(smoke_dir: Path) -> str | None:
    """Move invalid/incomplete smoke files (excluding attempts/) into attempts/preserved_invalid_<ts>/."""
    smoke_dir = Path(smoke_dir)
    if not smoke_dir.exists():
        return None
    stale_items = [child for child in smoke_dir.iterdir() if child.name != "attempts"]
    if not stale_items:
        return None
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    preserved_dir = smoke_dir / "attempts" / f"preserved_invalid_{ts}"
    preserved_dir.mkdir(parents=True, exist_ok=True)
    for child in stale_items:
        shutil.move(str(child), str(preserved_dir / child.name))
    return str(preserved_dir)


def _promote_validated_track_a_smoke(attempt_dir: Path, canonical_dir: Path, validation_receipt: dict[str, Any]) -> None:
    """Atomically promote validated Track A smoke-8 artifacts from isolated attempt dir into canonical smoke_dir."""
    canonical_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("visual_trace.jsonl", "run_receipt.json", "generated_captions.json", PROGRESS_FILENAME):
        src = attempt_dir / fname
        if src.exists():
            dst = canonical_dir / fname
            tmp = canonical_dir / f".{fname}.tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
    att_eval = attempt_dir / "eval_out"
    if att_eval.exists() and att_eval.is_dir():
        can_eval = canonical_dir / "eval_out"
        can_eval.mkdir(parents=True, exist_ok=True)
        for p in att_eval.iterdir():
            if p.is_file():
                dst = can_eval / p.name
                tmp = can_eval / f".{p.name}.tmp"
                shutil.copy2(p, tmp)
                os.replace(tmp, dst)
    atomic_write_json(canonical_dir / "VALIDATION_RECEIPT.json", validation_receipt)


def validate_ext_track_b_run_receipt(
    receipt_path: Path | str,
    *,
    model_key: str,
    expected_git_sha: str,
    expected_conditions: tuple[str, ...] | list[str] = REAL_DISP_TRACK_B_CONDITIONS,
    expected_manifest_sha256: str | None = None,
    expected_n_rows: int = 2400,
) -> dict[str, Any]:
    """Strictly validate a Track B `run_receipt.json` generated by v3_clean runners."""
    rp = Path(receipt_path)
    errors: list[str] = []
    if not rp.exists():
        return {"passed": False, "receipt_path": str(rp), "errors": [f"MISSING_RUN_RECEIPT:{rp}"]}
    try:
        rec = read_json(rp)
    except Exception as exc:
        return {"passed": False, "receipt_path": str(rp), "errors": [f"UNREADABLE_RUN_RECEIPT:{exc}"]}

    exp_model_id = EXT_TRACK_B_MODEL_IDS.get(model_key)
    exp_backend = EXT_EXPECTED_REAL_BACKEND_MODES.get(model_key)
    if not exp_model_id or not exp_backend:
        errors.append(f"UNKNOWN_EXT_MODEL_KEY:{model_key}")
    if str(rec.get("status", "")) != "COMPLETED":
        errors.append(f"RECEIPT_STATUS_NOT_COMPLETED:{rec.get('status')}")
    bm = str(rec.get("backend_mode", ""))
    if exp_backend and bm != exp_backend:
        errors.append(f"RECEIPT_BACKEND_MISMATCH:{bm}!={exp_backend}")
    if any(tok in bm.upper() for tok in ("MOCK", "DRY", "SYNTHETIC")):
        errors.append(f"RECEIPT_MOCK_BACKEND:{bm}")
    if rec.get("dry_run") is True:
        errors.append("RECEIPT_DRY_RUN_TRUE")
    if exp_model_id and str(rec.get("model_id", "")) != exp_model_id:
        errors.append(f"RECEIPT_MODEL_ID_MISMATCH:{rec.get('model_id')}!={exp_model_id}")
    obs_git = str(rec.get("source_git_sha", ""))
    if not _is_hex40(expected_git_sha) or obs_git.lower() != str(expected_git_sha).lower():
        errors.append(f"RECEIPT_GIT_SHA_MISMATCH:{obs_git}!={expected_git_sha}")
    if expected_manifest_sha256 is not None:
        obs_msha = str(rec.get("manifest_file_sha256", ""))
        if obs_msha.lower() != str(expected_manifest_sha256).lower():
            errors.append(f"RECEIPT_MANIFEST_SHA256_MISMATCH:{obs_msha}!={expected_manifest_sha256}")
    if int(rec.get("n_rows_written", -1)) != int(expected_n_rows):
        errors.append(f"RECEIPT_N_ROWS_MISMATCH:{rec.get('n_rows_written')}!={expected_n_rows}")
    if int(rec.get("n_error", 0)) != 0:
        errors.append(f"RECEIPT_NONZERO_ERRORS:{rec.get('n_error')}")
    obs_conds = list(rec.get("conditions", []))
    if set(obs_conds) != set(expected_conditions) or len(obs_conds) != len(expected_conditions):
        errors.append(f"RECEIPT_CONDITIONS_MISMATCH:{obs_conds}!={list(expected_conditions)}")

    return {
        "passed": len(errors) == 0,
        "receipt_path": str(rp),
        "model_key": model_key,
        "source_git_sha": obs_git,
        "n_rows_written": rec.get("n_rows_written"),
        "errors": errors,
    }


def verify_completed_e2_assets_strict(
    *,
    ext_root: Path,
    config_path: Path,
    e2_runtime_root: Path,
    expected_e2_git_sha: str | None = None,
    require_smoke30: bool = True,
    require_track_b_run_receipts: bool = True,
    verify_sha256_ledger: bool = False,
    expected_sha256_ledger: dict[str, str] | None = None,
    models: tuple[str, ...] | list[str] = ("qwen35_9b", "mistral", "videollama", "qwen35_27b", "qwen38"),
) -> dict[str, Any]:
    """Strictly verify all 14,990 completed E2 formal predictions + smoke gates on disk WITHOUT modifying files
    and WITHOUT running any GPU inference.

    Fail-closed: ANY mismatch (git SHA, prediction SHA-256 vs receipt, visual parity, row count, GT consistency,
    backend, model_id, frozen manifests, or optional SHA-256 ledger) marks `passed=False` so recovery blocks
    immediately rather than silently archiving or re-running protected E2 GPU jobs.
    """
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = ext_root / "manifests"
    gates_dir = e2_runtime_root / "gates"
    formal_dir = e2_runtime_root / "formal"
    smoke_min_parse = float(cfg.get("guards", {}).get("smoke_min_parse_rate", 0.98))

    pinned_e2_sha = (
        expected_e2_git_sha
        or cfg.get("completed_execution_provenance", {}).get("e2_completed_real_execution")
        or COMPLETED_E2_REAL_EXECUTION_GIT_SHA
    )

    errors: list[str] = []
    if not _is_hex40(pinned_e2_sha):
        errors.append(f"INVALID_EXPECTED_E2_GIT_SHA:{pinned_e2_sha}")

    # 1. Frozen extension manifests must remain untouched
    ext_man_chk = verify_extension_manifest_checksums(ext_root)
    if not ext_man_chk["passed"]:
        errors.append(f"FROZEN_EXT_MANIFEST_MISMATCH:{ext_man_chk['mismatches']}")

    # 2. E2 Preflight receipt
    preflight_p = gates_dir / "E2_PREFLIGHT_RECEIPT.json"
    preflight_ok = False
    if not preflight_p.exists():
        errors.append(f"MISSING_E2_PREFLIGHT_RECEIPT:{preflight_p}")
    else:
        try:
            pre_rec = read_json(preflight_p)
            preflight_ok = bool(pre_rec.get("overall_passed"))
            if not preflight_ok:
                errors.append("E2_PREFLIGHT_RECEIPT_NOT_PASSED")
        except Exception as exc:
            errors.append(f"UNREADABLE_E2_PREFLIGHT_RECEIPT:{exc}")

    # 3. Track A Smoke-8 visual parity + live visual trace verification
    smoke_ids_file = man_dir / "TRACK_A_REAL_DISP_SMOKE8_VIDEO_IDS.txt"
    smoke_video_ids = [x.strip() for x in smoke_ids_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    rd_cap_path = man_dir / "TRACK_A_REAL_DISP_2990_CAP.json"
    rd_sims_path = man_dir / "TRACK_A_REAL_DISP_2990_SIMS.json"

    t7_smoke_dir = gates_dir / "track_a_t7v1_smoke8"
    rd_smoke_dir = gates_dir / "track_a_real_disp_smoke8"
    t7_ext_cap_p = Path(bn["external_test_d7_cap"])
    t7_ext_sha: str | None = None
    if t7_ext_cap_p.exists():
        # Match LF-normalized SHA when verifying Linux BN receipts from Windows, otherwise raw file SHA
        raw_s = sha256_file(t7_ext_cap_p)
        lf_s = sha256_lf_file(t7_ext_cap_p)
        t7_ext_sha = raw_s
        t7_rec_p = t7_smoke_dir / "run_receipt.json"
        if t7_rec_p.exists():
            try:
                if str(read_json(t7_rec_p).get("ext_path_sha256", "")).lower() == lf_s.lower():
                    t7_ext_sha = lf_s
            except Exception:
                pass
    t7_smoke_val = _validate_track_a_smoke_dir(
        t7_smoke_dir,
        expected_arm_name="T7V1_SMOKE8",
        expected_video_ids=smoke_video_ids,
        expected_ext_path_sha256=t7_ext_sha,
        expected_git_sha=pinned_e2_sha,
    )
    rd_smoke_val = _validate_track_a_smoke_dir(
        rd_smoke_dir,
        expected_arm_name="A7_REAL_DISP_SMOKE8",
        expected_video_ids=smoke_video_ids,
        expected_ext_path_sha256=sha256_file(rd_cap_path),
        expected_git_sha=pinned_e2_sha,
    )
    if not t7_smoke_val["passed"]:
        errors.append(f"E2_TRACK_A_T7V1_SMOKE8_INVALID:{t7_smoke_val['reasons']}")
    if not rd_smoke_val["passed"]:
        errors.append(f"E2_TRACK_A_REAL_DISP_SMOKE8_INVALID:{rd_smoke_val['reasons']}")

    parity_live: dict[str, Any] = {"passed": False}
    t7_trace = t7_smoke_dir / "visual_trace.jsonl"
    rd_trace = rd_smoke_dir / "visual_trace.jsonl"
    if t7_trace.exists() and rd_trace.exists():
        parity_live = verify_track_a_visual_trace_parity(
            baseline_trace_path=t7_trace,
            swap_trace_paths={"A7_REAL_DISP_SMOKE8": rd_trace},
            expected_baseline_ids=smoke_video_ids,
            expected_swap_ids=smoke_video_ids,
        )
        if not parity_live.get("passed"):
            errors.append(f"E2_TRACK_A_LIVE_VISUAL_PARITY_FAILED:{parity_live}")
    else:
        errors.append("MISSING_TRACK_A_SMOKE8_VISUAL_TRACES")

    parity_receipt_p = gates_dir / "E2_TRACK_A_VISUAL_PARITY_RECEIPT.json"
    if not parity_receipt_p.exists():
        errors.append(f"MISSING_VISUAL_PARITY_RECEIPT:{parity_receipt_p}")
    else:
        try:
            if not bool(read_json(parity_receipt_p).get("passed")):
                errors.append("VISUAL_PARITY_RECEIPT_NOT_PASSED")
        except Exception as exc:
            errors.append(f"UNREADABLE_VISUAL_PARITY_RECEIPT:{exc}")

    # 4. Track A Formal A7_REAL_DISP (2,990 rows + strict receipt binding)
    pred_name = f"{Path(bn['evcap_checkpoint']).stem}_generated_captions.json".replace("train_", "eval_", 1)
    ta_formal_dir = formal_dir / "track_a_real_disp"
    ta_pred_path = ta_formal_dir / "eval_out" / pred_name
    ta_receipt_path = ta_formal_dir / "run_receipt.json"
    expected_ta_keys = set(read_json(rd_cap_path).keys())
    ta_formal_val = validate_ext_track_a_formal_predictions(
        ta_pred_path,
        expected_keys=expected_ta_keys,
        receipt_path=ta_receipt_path,
        expected_arm="A7_REAL_DISP",
        expected_git_sha=pinned_e2_sha,
        expected_ext_cap_path=rd_cap_path,
        expected_ext_sims_path=rd_sims_path,
        require_sims_sha256=True,
        expected_text_topn=7,
        expected_visual_topn=1,
        expected_smoke_limit=0,
    )
    if not ta_formal_val["passed"]:
        errors.append(f"E2_TRACK_A_FORMAL_INVALID:{ta_formal_val['errors']}")

    total_verified_rows = 2990 if ta_formal_val["passed"] else 0

    # 5. Track B REAL-DISP All 5 Models (5 x 2,400 = 12,000 formal rows + smoke-30 + run_receipt.json)
    smoke_manifest = man_dir / "EREAL_REAL_DISP_SMOKE30_MANIFEST.jsonl"
    full_manifest = man_dir / "EREAL_REAL_DISP_600_MANIFEST.jsonl"
    smoke_items = read_jsonl(smoke_manifest)
    full_items = read_jsonl(full_manifest)
    smoke_ids = {str(it["item_id"]) for it in smoke_items}
    smoke_gt = {str(it["item_id"]): str(it["correct_presented_letter"]).strip().upper() for it in smoke_items}
    full_ids = {str(it["item_id"]) for it in full_items}
    full_gt = {str(it["item_id"]): str(it["correct_presented_letter"]).strip().upper() for it in full_items}
    full_manifest_sha = sha256_lf_file(full_manifest)

    tb_checks: dict[str, Any] = {}
    for mkey in models:
        m_formal_dir = formal_dir / f"track_b_real_disp_{mkey}"
        m_pred_p = m_formal_dir / "predictions.jsonl"
        m_rec_p = m_formal_dir / "run_receipt.json"
        m_smoke_dir = gates_dir / f"track_b_real_disp_smoke30_{mkey}"
        m_smoke_p = m_smoke_dir / "predictions.jsonl"

        f_val = validate_ext_track_b_predictions(
            m_pred_p,
            model_key=mkey,
            expected_item_ids=full_ids,
            expected_conditions=REAL_DISP_TRACK_B_CONDITIONS,
            correct_letter_by_item=full_gt,
            require_real_backend=True,
            expected_git_sha=pinned_e2_sha,
            min_parse_rate=smoke_min_parse,
            reject_mock=True,
        )
        r_val: dict[str, Any] = {"passed": True, "skipped": True}
        if require_track_b_run_receipts or m_rec_p.exists():
            r_val = validate_ext_track_b_run_receipt(
                m_rec_p,
                model_key=mkey,
                expected_git_sha=pinned_e2_sha,
                expected_conditions=REAL_DISP_TRACK_B_CONDITIONS,
                expected_manifest_sha256=full_manifest_sha,
                expected_n_rows=2400,
            )
        s_val: dict[str, Any] = {"passed": True, "skipped": True}
        if require_smoke30:
            s_val = validate_ext_track_b_predictions(
                m_smoke_p,
                model_key=mkey,
                expected_item_ids=smoke_ids,
                expected_conditions=REAL_DISP_TRACK_B_CONDITIONS,
                correct_letter_by_item=smoke_gt,
                require_real_backend=True,
                expected_git_sha=pinned_e2_sha,
                min_parse_rate=smoke_min_parse,
                reject_mock=True,
            )

        m_ok = bool(f_val["passed"] and r_val["passed"] and s_val["passed"])
        if m_ok:
            total_verified_rows += 2400
        else:
            if not f_val["passed"]:
                errors.append(f"E2_TRACK_B_FORMAL_INVALID:{mkey}:{f_val['errors']}")
            if not r_val["passed"]:
                errors.append(f"E2_TRACK_B_RECEIPT_INVALID:{mkey}:{r_val['errors']}")
            if not s_val["passed"]:
                errors.append(f"E2_TRACK_B_SMOKE30_INVALID:{mkey}:{s_val['errors']}")
        tb_checks[mkey] = {
            "passed": m_ok,
            "formal_validation": f_val,
            "run_receipt_validation": r_val,
            "smoke30_validation": s_val,
        }

    # 6. Optional exact SHA-256 ledger verification against f467acee/SHA256SUMS.txt
    ledger_res: dict[str, Any] = {"checked": False, "passed": True, "mismatches": []}
    if verify_sha256_ledger or expected_sha256_ledger is not None:
        ledger_map = expected_sha256_ledger if expected_sha256_ledger is not None else COMPLETED_E2_VERIFIED_SHA256
        mismatches: list[str] = []
        for rel, exp_h in ledger_map.items():
            fp = e2_runtime_root / rel
            if not fp.exists():
                mismatches.append(f"MISSING_LEDGER_FILE:{rel}")
                continue
            obs_h = sha256_file(fp)
            if obs_h.lower() != str(exp_h).lower():
                mismatches.append(f"LEDGER_SHA256_MISMATCH:{rel}:{obs_h}!={exp_h}")
        ledger_res = {
            "checked": True,
            "passed": len(mismatches) == 0,
            "n_files_checked": len(ledger_map),
            "mismatches": mismatches,
        }
        if mismatches:
            errors.extend(mismatches)

    return {
        "passed": len(errors) == 0,
        "verified_at_utc": utcnow(),
        "expected_e2_git_sha": pinned_e2_sha,
        "total_verified_e2_formal_rows": total_verified_rows,
        "expected_e2_formal_rows": 2990 + 2400 * len(models),
        "extension_manifests": ext_man_chk,
        "preflight_ok": preflight_ok,
        "track_a": {
            "smoke_t7v1": t7_smoke_val,
            "smoke_real_disp": rd_smoke_val,
            "visual_parity": parity_live,
            "formal": ta_formal_val,
        },
        "track_b": tb_checks,
        "sha256_ledger_check": ledger_res,
        "errors": errors,
    }


def _run_or_recover_track_a_smoke(
    *,
    smoke_dir: Path,
    arm_name: str,
    model_label: str,
    ext_cap_path: Path | str,
    ext_sims_path: Path | str,
    smoke_ids_file: Path,
    expected_video_ids: list[str],
    bn: dict[str, Any],
    env_evcap: dict[str, str],
    logs_dir: Path,
    git_sha: str,
    expected_existing_git_sha: str | None = None,
    protect_existing_e2: bool = False,
    full_state: dict[str, Any] | None = None,
    full_state_path: Path | None = None,
    subprocess_runner: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Validate existing Track A smoke-8 directory; if invalid/incomplete, archive & re-run unless protected."""
    ext_sha = sha256_file(ext_cap_path) if Path(ext_cap_path).exists() else None
    check_git_sha = expected_existing_git_sha or git_sha
    existing_val = _validate_track_a_smoke_dir(
        smoke_dir,
        expected_arm_name=arm_name,
        expected_video_ids=expected_video_ids,
        expected_ext_path_sha256=ext_sha,
        expected_git_sha=check_git_sha,
    )
    if existing_val["passed"]:
        return {
            "action": "REUSED_VALIDATED_SMOKE",
            "smoke_dir": str(smoke_dir),
            "preserved_dir": None,
            "validation": existing_val,
        }

    if protect_existing_e2:
        raise RuntimeError(
            f"PROTECTED_E2_TRACK_A_SMOKE_INVALID:{arm_name}:expected_git_sha={check_git_sha}:reasons={existing_val['reasons']}"
        )

    preserved_dir = _archive_invalid_smoke_dir(smoke_dir)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    attempt_dir = smoke_dir / "attempts" / f"attempt_{ts}"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    if full_state is not None and full_state_path is not None:
        set_active_stage(
            full_state, full_state_path, phase="E2_TRACK_A_SMOKE", stage_id="e2_track_a_smoke",
            model=model_label, expected_records=len(expected_video_ids),
            output_path=str(attempt_dir), attempt_dir=str(attempt_dir), reset_attempt=True,
        )

    cmd = build_ext_track_a_real_disp_command(
        bn_paths=bn,
        ext_cap_path=ext_cap_path,
        ext_sims_path=ext_sims_path,
        task_out_dir=attempt_dir,
        arm_name=arm_name,
        expected_video_ids_file=smoke_ids_file,
        smoke_limit=len(expected_video_ids),
        record_visual_trace=True,
        source_git_sha=git_sha,
        wrap_flock_gpu_lock=True,
    )
    runner = subprocess_runner or _run_cmd
    runner(
        cmd, Path(bn["evcap_work_dir"]), logs_dir / "e2_track_a_smoke8.log", env_extra=env_evcap,
        full_state=full_state, full_state_path=full_state_path, stage_id="e2_track_a_smoke",
    )

    att_val = _validate_track_a_smoke_dir(
        attempt_dir,
        expected_arm_name=arm_name,
        expected_video_ids=expected_video_ids,
        expected_ext_path_sha256=ext_sha,
        expected_git_sha=git_sha,
    )
    if not att_val["passed"]:
        atomic_write_json(attempt_dir / "VALIDATION_RECEIPT.json", att_val)
        raise RuntimeError(f"E2_TRACK_A_SMOKE_VALIDATION_FAILED:{arm_name}:{att_val}")

    _promote_validated_track_a_smoke(attempt_dir, smoke_dir, att_val)
    return {
        "action": "RECOVERED_AND_PROMOTED" if preserved_dir else "EXECUTED_AND_PROMOTED",
        "smoke_dir": str(smoke_dir),
        "attempt_dir": str(attempt_dir),
        "preserved_dir": preserved_dir,
        "previous_invalid_reasons": existing_val["reasons"],
        "validation": att_val,
    }


def run_e2_track_a_server(
    *,
    ext_root: Path,
    config_path: Path,
    runtime_root: Path,
    expected_existing_git_sha: str | None = None,
    protect_existing_e2: bool = False,
    full_state: dict[str, Any] | None = None,
    full_state_path: Path | None = None,
    subprocess_runner: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Run Track A REAL-DISP smoke-8 visual parity gate, then formal 2,990 inference & validation.

    When `expected_existing_git_sha` is supplied (e.g., `8c6f07ca...` for completed E2 assets),
    existing validated smoke & formal artifacts matching that exact pinned SHA are reused with
    ZERO GPU re-execution. When `protect_existing_e2=True`, any validation failure blocks
    immediately without archiving or re-running GPU inference.
    """
    _assert_e2_preflight_passed(runtime_root)
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = ext_root / "manifests"
    gates_dir = runtime_root / "gates"
    formal_dir = runtime_root / "formal" / "track_a_real_disp"
    logs_dir = runtime_root / "logs"
    gates_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    env_evcap = {
        "PYTHONPATH": f"{bn['direction_d_readonly_root']}/src:{bn['ext_deploy_root']}/src:{os.environ.get('PYTHONPATH', '')}",
        "TORCH_HOME": bn["torch_home"],
        "HF_HOME": bn["hf_cache"],
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
    }
    smoke_ids_file = man_dir / "TRACK_A_REAL_DISP_SMOKE8_VIDEO_IDS.txt"
    smoke_video_ids = [x.strip() for x in smoke_ids_file.read_text(encoding="utf-8").splitlines() if x.strip()]

    # 1. Smoke-8 Visual Tensor Parity Gate (T7V1_SMOKE8 vs A7_REAL_DISP_SMOKE8) with strict recovery (P1-1)
    t7_smoke_dir = gates_dir / "track_a_t7v1_smoke8"
    rd_smoke_dir = gates_dir / "track_a_real_disp_smoke8"
    t7_trace = t7_smoke_dir / "visual_trace.jsonl"
    rd_trace = rd_smoke_dir / "visual_trace.jsonl"

    git_sha = resolve_git_sha(ext_root)
    reuse_git_sha = expected_existing_git_sha or git_sha
    t7_smoke_res = _run_or_recover_track_a_smoke(
        smoke_dir=t7_smoke_dir,
        arm_name="T7V1_SMOKE8",
        model_label="evcap_vicuna7b_t7v1_smoke",
        ext_cap_path=bn["external_test_d7_cap"],
        ext_sims_path=bn["external_test_d7_sims"],
        smoke_ids_file=smoke_ids_file,
        expected_video_ids=smoke_video_ids,
        bn=bn,
        env_evcap=env_evcap,
        logs_dir=logs_dir,
        git_sha=git_sha,
        expected_existing_git_sha=reuse_git_sha,
        protect_existing_e2=protect_existing_e2,
        full_state=full_state,
        full_state_path=full_state_path,
        subprocess_runner=subprocess_runner,
    )
    rd_smoke_res = _run_or_recover_track_a_smoke(
        smoke_dir=rd_smoke_dir,
        arm_name="A7_REAL_DISP_SMOKE8",
        model_label="evcap_vicuna7b_real_disp_smoke",
        ext_cap_path=man_dir / "TRACK_A_REAL_DISP_2990_CAP.json",
        ext_sims_path=man_dir / "TRACK_A_REAL_DISP_2990_SIMS.json",
        smoke_ids_file=smoke_ids_file,
        expected_video_ids=smoke_video_ids,
        bn=bn,
        env_evcap=env_evcap,
        logs_dir=logs_dir,
        git_sha=git_sha,
        expected_existing_git_sha=reuse_git_sha,
        protect_existing_e2=protect_existing_e2,
        full_state=full_state,
        full_state_path=full_state_path,
        subprocess_runner=subprocess_runner,
    )

    parity = verify_track_a_visual_trace_parity(
        baseline_trace_path=t7_trace,
        swap_trace_paths={"A7_REAL_DISP_SMOKE8": rd_trace},
        expected_baseline_ids=smoke_video_ids,
        expected_swap_ids=smoke_video_ids,
    )
    if not protect_existing_e2:
        atomic_write_json(gates_dir / "E2_TRACK_A_VISUAL_PARITY_RECEIPT.json", parity)
    if not parity["passed"]:
        raise RuntimeError(f"E2_TRACK_A_VISUAL_PARITY_FAILED: {parity}")

    # 2. Formal Track A A7_REAL_DISP (2,990 rows, visual_topn=1) with safe resume & strict receipt binding
    pred_name = f"{Path(bn['evcap_checkpoint']).stem}_generated_captions.json".replace("train_", "eval_", 1)
    pred_rel = f"eval_out/{pred_name}"
    rd_cap_path = man_dir / "TRACK_A_REAL_DISP_2990_CAP.json"
    rd_sims_path = man_dir / "TRACK_A_REAL_DISP_2990_SIMS.json"
    expected_keys = set(read_json(rd_cap_path).keys())

    def _val_ta(pred_p: Path, receipt_dir: Path | None = None, exp_git: str | None = None) -> dict[str, Any]:
        rdir = receipt_dir or pred_p.parent.parent
        return validate_ext_track_a_formal_predictions(
            pred_p,
            expected_keys=expected_keys,
            receipt_path=rdir / "run_receipt.json",
            expected_arm="A7_REAL_DISP",
            expected_git_sha=(exp_git or git_sha),
            expected_ext_cap_path=rd_cap_path,
            expected_ext_sims_path=rd_sims_path,
            require_sims_sha256=True,
            expected_text_topn=7,
            expected_visual_topn=1,
            expected_smoke_limit=0,
        )

    if protect_existing_e2:
        canonical_pred = formal_dir / pred_rel
        existing_formal_val = _val_ta(canonical_pred, formal_dir, exp_git=reuse_git_sha)
        if not existing_formal_val["passed"]:
            raise RuntimeError(
                f"PROTECTED_E2_TRACK_A_FORMAL_INVALID:expected_git_sha={reuse_git_sha}:errors={existing_formal_val['errors']}"
            )
        return {
            "status": "COMPLETED_SKIPPED_EXISTING",
            "pred_file": str(canonical_pred),
            "smoke_t7v1": t7_smoke_res,
            "smoke_real_disp": rd_smoke_res,
            "visual_parity": parity,
            "validation": existing_formal_val,
        }

    plan = prepare_safe_resume_or_attempt(
        canonical_dir=formal_dir,
        pred_relpath=pred_rel,
        validate_fn=lambda p: _val_ta(p, formal_dir, exp_git=reuse_git_sha),
    )
    if plan["action"] == "SKIP_VALIDATED":
        return {
            "status": "COMPLETED_SKIPPED_EXISTING",
            "pred_file": plan["canonical_pred"],
            "smoke_t7v1": t7_smoke_res,
            "smoke_real_disp": rd_smoke_res,
            "visual_parity": parity,
            "validation": plan["validation"],
        }

    attempt_dir = Path(plan["attempt_dir"])
    if full_state is not None and full_state_path is not None:
        full_state["stages"]["e2_track_a_formal"]["preserved_dir"] = plan["preserved_dir"]
        set_active_stage(
            full_state, full_state_path, phase="E2_TRACK_A_FORMAL", stage_id="e2_track_a_formal",
            model="evcap_vicuna7b", expected_records=2990,
            output_path=str(attempt_dir), attempt_dir=str(attempt_dir), reset_attempt=True,
        )

    cmd_formal = build_ext_track_a_real_disp_command(
        bn_paths=bn,
        ext_cap_path=man_dir / "TRACK_A_REAL_DISP_2990_CAP.json",
        ext_sims_path=man_dir / "TRACK_A_REAL_DISP_2990_SIMS.json",
        task_out_dir=attempt_dir,
        arm_name="A7_REAL_DISP",
        source_git_sha=git_sha,
        wrap_flock_gpu_lock=True,
    )
    runner = subprocess_runner or _run_cmd
    runner(
        cmd_formal, Path(bn["evcap_work_dir"]), logs_dir / "e2_track_a_real_disp.log", env_extra=env_evcap,
        full_state=full_state, full_state_path=full_state_path, stage_id="e2_track_a_formal",
    )

    attempt_pred = attempt_dir / pred_rel
    val_res = _val_ta(attempt_pred, attempt_dir, exp_git=git_sha)
    if not val_res["passed"]:
        atomic_write_json(attempt_dir / "VALIDATION_RECEIPT.json", val_res)
        raise RuntimeError(f"E2_TRACK_A_VALIDATION_FAILED: {val_res}")

    promoted = promote_validated_attempt(
        attempt_dir=attempt_dir,
        canonical_dir=formal_dir,
        pred_relpath=pred_rel,
        validation_receipt=val_res,
    )
    return {
        "status": "COMPLETED",
        "pred_file": str(promoted),
        "preserved_dir": plan["preserved_dir"],
        "smoke_t7v1": t7_smoke_res,
        "smoke_real_disp": rd_smoke_res,
        "visual_parity": parity,
        "validation": val_res,
    }


def run_e2_track_b_server(
    *,
    ext_root: Path,
    config_path: Path,
    runtime_root: Path,
    models: tuple[str, ...] | list[str] = ("qwen35_9b", "mistral", "videollama", "qwen35_27b", "qwen38"),
    expected_existing_git_sha: str | None = None,
    protect_existing_e2: bool = False,
    full_state: dict[str, Any] | None = None,
    full_state_path: Path | None = None,
    subprocess_runner: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Run Track B REAL-DISP smoke-30 + formal 2,400 rows per model with hard gate, safe resume & failure isolation.

    When `expected_existing_git_sha` is supplied, existing validated formal predictions matching that exact
    pinned SHA are skipped cleanly (`COMPLETED_SKIPPED_EXISTING`) with zero GPU re-execution.
    When `protect_existing_e2=True`, any validation failure blocks immediately without archiving or re-running.
    """
    _assert_e2_preflight_passed(runtime_root)
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = ext_root / "manifests"
    smoke_manifest = man_dir / "EREAL_REAL_DISP_SMOKE30_MANIFEST.jsonl"
    full_manifest = man_dir / "EREAL_REAL_DISP_600_MANIFEST.jsonl"
    smoke_items = read_jsonl(smoke_manifest)
    full_items = read_jsonl(full_manifest)
    smoke_ids = {it["item_id"] for it in smoke_items}
    smoke_gt = {it["item_id"]: it["correct_presented_letter"] for it in smoke_items}
    full_ids = {it["item_id"] for it in full_items}
    full_gt = {it["item_id"]: it["correct_presented_letter"] for it in full_items}

    git_sha = resolve_git_sha(ext_root)
    reuse_git_sha = expected_existing_git_sha or git_sha
    logs_dir = runtime_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    smoke_min_parse = float(cfg["guards"].get("smoke_min_parse_rate", 0.98))
    runner = subprocess_runner or _run_cmd

    results: dict[str, Any] = {}
    for mkey in models:
        m_smoke_dir = runtime_root / "gates" / f"track_b_real_disp_smoke30_{mkey}"
        m_formal_dir = runtime_root / "formal" / f"track_b_real_disp_{mkey}"
        s_sid = f"e2_track_b_smoke_{mkey}"
        f_sid = f"e2_track_b_formal_{mkey}"

        def _val_tb_formal(pred_p: Path, _m: str = mkey, _exp_git: str = git_sha) -> dict[str, Any]:
            return validate_ext_track_b_predictions(
                pred_p,
                model_key=_m,
                expected_item_ids=full_ids,
                expected_conditions=REAL_DISP_TRACK_B_CONDITIONS,
                correct_letter_by_item=full_gt,
                require_real_backend=True,
                expected_git_sha=_exp_git,
                min_parse_rate=smoke_min_parse,
            )

        if protect_existing_e2:
            existing_val = _val_tb_formal(m_formal_dir / "predictions.jsonl", _m=mkey, _exp_git=reuse_git_sha)
            if not existing_val["passed"]:
                err_msg = (
                    f"PROTECTED_E2_TRACK_B_FORMAL_INVALID:{mkey}:expected_git_sha={reuse_git_sha}:errors={existing_val['errors']}"
                )
                results[mkey] = {"status": "BLOCKED_PROTECTED_E2", "model": mkey, "error": err_msg, "validation": existing_val}
                continue
            results[mkey] = {"status": "COMPLETED_SKIPPED_EXISTING", "validation": existing_val}
            continue

        plan = prepare_safe_resume_or_attempt(
            canonical_dir=m_formal_dir,
            pred_relpath="predictions.jsonl",
            validate_fn=lambda p, _m=mkey: _val_tb_formal(p, _m=_m, _exp_git=reuse_git_sha),
        )
        if plan["action"] == "SKIP_VALIDATED":
            results[mkey] = {"status": "COMPLETED_SKIPPED_EXISTING", "validation": plan["validation"]}
            continue

        try:
            # Step 1: Smoke-30 (120 rows)
            if full_state is not None and full_state_path is not None:
                set_active_stage(
                    full_state, full_state_path, phase="E2_TRACK_B_SMOKE", stage_id=s_sid,
                    model=mkey, expected_records=120,
                    output_path=str(m_smoke_dir / "predictions.jsonl"),
                    attempt_dir=str(m_smoke_dir), reset_attempt=True,
                )
            smoke_pred = m_smoke_dir / "predictions.jsonl"
            smoke_val_p = m_smoke_dir / "VALIDATION_RECEIPT.json"
            smoke_already_ok = False
            if smoke_pred.exists() and smoke_val_p.exists():
                sv_live = validate_ext_track_b_predictions(
                    smoke_pred,
                    model_key=mkey,
                    expected_item_ids=smoke_ids,
                    expected_conditions=REAL_DISP_TRACK_B_CONDITIONS,
                    correct_letter_by_item=smoke_gt,
                    require_real_backend=True,
                    expected_git_sha=reuse_git_sha,
                    min_parse_rate=smoke_min_parse,
                )
                smoke_already_ok = bool(sv_live["passed"])
                smoke_val = sv_live
            if not smoke_already_ok:
                cmd_s = build_ext_track_b_real_disp_command(
                    model_key=mkey,
                    bn_paths=bn,
                    manifest_path=smoke_manifest,
                    out_dir=m_smoke_dir,
                    resolved_git_sha=git_sha,
                )
                runner(
                    cmd_s, ext_root, logs_dir / f"e2_track_b_smoke30_{mkey}.log",
                    full_state=full_state, full_state_path=full_state_path, stage_id=s_sid,
                )
                smoke_val = validate_ext_track_b_predictions(
                    smoke_pred,
                    model_key=mkey,
                    expected_item_ids=smoke_ids,
                    expected_conditions=REAL_DISP_TRACK_B_CONDITIONS,
                    correct_letter_by_item=smoke_gt,
                    require_real_backend=True,
                    expected_git_sha=git_sha,
                    min_parse_rate=smoke_min_parse,
                )
            atomic_write_json(smoke_val_p, smoke_val)
            if not smoke_val["passed"]:
                raise RuntimeError(f"SMOKE30_FAILED:{mkey}:{smoke_val}")

            # Step 2: Formal 600 x 4 = 2,400 rows in isolated attempt directory
            attempt_dir = Path(plan["attempt_dir"])
            if full_state is not None and full_state_path is not None:
                full_state["stages"][f_sid]["preserved_dir"] = plan["preserved_dir"]
                set_active_stage(
                    full_state, full_state_path, phase="E2_TRACK_B_FORMAL", stage_id=f_sid,
                    model=mkey, expected_records=2400,
                    output_path=str(attempt_dir / "predictions.jsonl"),
                    attempt_dir=str(attempt_dir), reset_attempt=True,
                )
            cmd_f = build_ext_track_b_real_disp_command(
                model_key=mkey,
                bn_paths=bn,
                manifest_path=full_manifest,
                out_dir=attempt_dir,
                resolved_git_sha=git_sha,
            )
            runner(
                cmd_f, ext_root, logs_dir / f"e2_track_b_formal_{mkey}.log",
                full_state=full_state, full_state_path=full_state_path, stage_id=f_sid,
            )
            formal_val = _val_tb_formal(attempt_dir / "predictions.jsonl", _m=mkey, _exp_git=git_sha)
            if not formal_val["passed"]:
                atomic_write_json(attempt_dir / "VALIDATION_RECEIPT.json", formal_val)
                raise RuntimeError(f"FORMAL_VALIDATION_FAILED:{mkey}:{formal_val}")

            promote_validated_attempt(
                attempt_dir=attempt_dir,
                canonical_dir=m_formal_dir,
                pred_relpath="predictions.jsonl",
                validation_receipt=formal_val,
            )
            results[mkey] = {
                "status": "COMPLETED",
                "preserved_dir": plan["preserved_dir"],
                "smoke": smoke_val,
                "validation": formal_val,
            }
        except Exception as exc:
            err_rec = {"status": "FAILED", "model": mkey, "error": str(exc), "failed_at_utc": utcnow()}
            atomic_write_json(m_formal_dir / "FAILURE_RECEIPT.json", err_rec)
            results[mkey] = err_rec

    completed_m = [m for m, r in results.items() if r.get("status") in ("COMPLETED", "COMPLETED_SKIPPED_EXISTING")]
    failed_m = [m for m, r in results.items() if r.get("status") not in ("COMPLETED", "COMPLETED_SKIPPED_EXISTING")]
    overall = "COMPLETED" if not failed_m else ("FAILED" if not completed_m else "PARTIAL_FAILURE")
    summary_payload = {
        "generated_at_utc": utcnow(),
        "overall_status": overall,
        "completed_models": completed_m,
        "failed_models": failed_m,
        "models": results,
    }
    if not protect_existing_e2:
        atomic_write_json(runtime_root / "E2_TRACK_B_EXECUTION_SUMMARY.json", summary_payload)
    if protect_existing_e2 and failed_m:
        raise RuntimeError(f"PROTECTED_E2_TRACK_B_VERIFICATION_FAILED:failed_models={failed_m}:{results}")
    return summary_payload


def _archive_prior_e2_analysis_files(analysis_dir: Path) -> str | None:
    """Archive any prior E2 analysis JSONs (e.g., 3-model partial scoped analysis) before regenerating."""
    analysis_dir = Path(analysis_dir)
    targets = (
        "E2_TRACK_A_REAL_DISP_ANALYSIS.json",
        "E2_TRACK_B_REAL_DISP_ANALYSIS.json",
        "E2_UNIFIED_ANALYSIS_SUMMARY.json",
    )
    existing = [analysis_dir / t for t in targets if (analysis_dir / t).exists()]
    if not existing:
        return None
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    arch_dir = analysis_dir / "archive_prior" / f"prior_{ts}"
    arch_dir.mkdir(parents=True, exist_ok=True)
    for src in existing:
        shutil.copy2(src, arch_dir / src.name)
    return str(arch_dir)


def _resolve_e2_expected_git_sha_strict(
    *,
    expected_e2_git_sha: str | None,
    expected_ext_git_sha: str | None,
    analysis_code_git_sha: str,
    pinned_completed_e2_sha: str | None,
    e2_runtime_root: Path,
) -> str:
    """Resolve the single exact pinned git SHA for E2 formal assets (NEVER arbitrary 40-hex SHAs).

    - If `expected_e2_git_sha` is explicitly provided -> MUST match that exact single SHA.
    - Else if `expected_ext_git_sha` is explicitly provided -> MUST match that exact single SHA.
    - Else -> closed 2-element pinned set `{analysis_code_git_sha, pinned_completed_e2_sha}`:
      if `e2_runtime_root` A7 receipt (or first present E2 Track B receipt/row) carries the exact
      pinned `pinned_completed_e2_sha`, bind ALL 6 E2 formal tasks uniformly to `pinned_completed_e2_sha`;
      otherwise bind ALL 6 E2 formal tasks uniformly to `analysis_code_git_sha`.
    """
    if expected_e2_git_sha is not None:
        return str(expected_e2_git_sha)
    if expected_ext_git_sha is not None:
        return str(expected_ext_git_sha)
    if pinned_completed_e2_sha and _is_hex40(pinned_completed_e2_sha):
        # Inspect A7 run_receipt.json first, then any Track B formal run_receipt.json or first row
        cand_receipts = [e2_runtime_root / "formal" / "track_a_real_disp" / "run_receipt.json"] + [
            e2_runtime_root / "formal" / f"track_b_real_disp_{m}" / "run_receipt.json"
            for m in TRACK_B_ALL5_MODELS
        ]
        for rp in cand_receipts:
            if rp.exists():
                try:
                    obs = str(read_json(rp).get("source_git_sha", "")).strip()
                    if obs.lower() == str(pinned_completed_e2_sha).lower():
                        return str(pinned_completed_e2_sha)
                    if obs:
                        break
                except Exception:
                    pass
        for m in TRACK_B_ALL5_MODELS:
            pp = e2_runtime_root / "formal" / f"track_b_real_disp_{m}" / "predictions.jsonl"
            if pp.exists():
                try:
                    with pp.open("r", encoding="utf-8") as fh:
                        first_line = fh.readline().strip()
                    if first_line:
                        obs = str(json.loads(first_line).get("source_git_sha", "")).strip()
                        if obs.lower() == str(pinned_completed_e2_sha).lower():
                            return str(pinned_completed_e2_sha)
                        if obs:
                            break
                except Exception:
                    pass
    return str(analysis_code_git_sha)


def run_e2_unified_analysis(
    *,
    ext_root: Path,
    config_path: Path,
    e1_runtime_root: Path,
    e2_runtime_root: Path,
    orig_d_runtime_root: Path | None = None,
    expected_orig_d_git_sha: str | None = None,
    expected_ext_git_sha: str | None = None,
    expected_e1_git_sha: str | None = None,
    expected_e2_git_sha: str | None = None,
    allow_mock_fallback: bool = False,
    allow_cider_mock_fallback: bool | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run Track A & Track B 4-condition extension analyses ONLY after fail-closed manifest, historical SHA,
    per-task provenance git SHA, and receipt-bound prediction validation.

    Separates `analysis_code_git_sha` from per-task prediction execution SHAs:
      - `original_direction_d` (42e2b631...)
      - `e1_two_27b_execution` (new fixed commit SHA)
      - `e2_real_disp_execution` (8c6f07ca... for completed real E2 assets, or current commit for fresh runs)
    """
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = ext_root / "manifests"
    d_man_dir = Path(bn["direction_d_readonly_root"]) / "manifests"
    analysis_dir = e2_runtime_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    archived_prior_analysis_dir = _archive_prior_e2_analysis_files(analysis_dir)

    expected_hist_shas = cfg.get("expected_historical_sha256_lf")
    if not isinstance(expected_hist_shas, dict):
        expected_hist_shas = {}
    min_parse_rate = float(cfg.get("guards", {}).get("smoke_min_parse_rate", 0.98))

    # Provenance-specific exact git SHAs (NEVER arbitrary 40-hex; NEVER guessed for Package 2 history!)
    analysis_code_git_sha = resolve_git_sha(ext_root)
    prov_cfg = cfg.get("completed_execution_provenance", {})
    orig_d_git_sha = (
        expected_orig_d_git_sha
        or prov_cfg.get("original_direction_d_formal_execution")
        or cfg.get("parent_commits", {}).get("direction_d_frozen_code")
    )
    e1_git_sha = expected_e1_git_sha or expected_ext_git_sha or analysis_code_git_sha
    pinned_e2_completed = prov_cfg.get("e2_completed_real_execution")
    e2_git_sha = _resolve_e2_expected_git_sha_strict(
        expected_e2_git_sha=expected_e2_git_sha,
        expected_ext_git_sha=expected_ext_git_sha,
        analysis_code_git_sha=analysis_code_git_sha,
        pinned_completed_e2_sha=pinned_e2_completed,
        e2_runtime_root=e2_runtime_root,
    )

    # Optional cross-check with original Direction D delivery manifest when orig_d_runtime_root is provided
    orig_d_delivery_git_err: str | None = None
    if (not allow_mock_fallback) and orig_d_runtime_root is not None:
        dm_p = Path(orig_d_runtime_root) / "delivery" / "DELIVERY_MANIFEST.json"
        if dm_p.exists():
            try:
                dm = read_json(dm_p)
                dm_sha = str(dm.get("git_sha", ""))
                if _is_hex40(dm_sha) and _is_hex40(orig_d_git_sha) and dm_sha.lower() != str(orig_d_git_sha).lower():
                    orig_d_delivery_git_err = f"ORIG_D_DELIVERY_GIT_SHA_MISMATCH:{dm_sha}!={orig_d_git_sha}"
            except Exception as exc:
                orig_d_delivery_git_err = f"ORIG_D_DELIVERY_MANIFEST_UNREADABLE:{exc}"

    # Fail-closed frozen manifest & 7-historical-SHA configuration checks (formal mode only)
    global_gate_errors: list[str] = []
    manifest_checks: dict[str, Any] = {}
    missing_hist_shas: list[str] = []
    if not allow_mock_fallback:
        ext_man_chk = verify_extension_manifest_checksums(ext_root)
        d_man_chk = _verify_direction_d_manifest_checksums(d_man_dir)
        manifest_checks = {"extension_manifests": ext_man_chk, "direction_d_manifests": d_man_chk}
        if not ext_man_chk["passed"]:
            global_gate_errors.append(f"FROZEN_EXT_MANIFEST_MISMATCH:{ext_man_chk['mismatches']}")
        if not d_man_chk["passed"]:
            global_gate_errors.append(f"FROZEN_DIRECTION_D_MANIFEST_MISMATCH:{d_man_chk['mismatches']}")
        missing_hist_shas = [k for k in REQUIRED_HISTORICAL_SHA_KEYS if not _is_hex64(expected_hist_shas.get(k))]
        if missing_hist_shas:
            global_gate_errors.append(f"MISSING_OR_INVALID_EXPECTED_HISTORICAL_SHAS:{','.join(missing_hist_shas)}")
        if not _is_hex40(orig_d_git_sha):
            global_gate_errors.append(f"INVALID_EXPECTED_ORIG_D_GIT_SHA:{orig_d_git_sha}")
        if not _is_hex40(e1_git_sha):
            global_gate_errors.append(f"INVALID_EXPECTED_E1_GIT_SHA:{e1_git_sha}")
        if not _is_hex40(e2_git_sha):
            global_gate_errors.append(f"INVALID_EXPECTED_E2_GIT_SHA:{e2_git_sha}")
        if orig_d_delivery_git_err:
            global_gate_errors.append(orig_d_delivery_git_err)

    provenance_record = {
        "analysis_code_git_sha": analysis_code_git_sha,
        "original_direction_d": orig_d_git_sha,
        "e1_two_27b_execution": e1_git_sha,
        "e2_real_disp_execution": e2_git_sha,
        "extension_e1_e2": e1_git_sha if e1_git_sha == e2_git_sha else f"MIXED(e1={e1_git_sha},e2={e2_git_sha})",
    }
    summary: dict[str, Any] = {
        "generated_at_utc": utcnow(),
        "analysis_code_git_sha": analysis_code_git_sha,
        "provenance_git_shas": provenance_record,
        "archived_prior_analysis_dir": archived_prior_analysis_dir,
        "manifest_checks": manifest_checks,
        "missing_or_invalid_expected_historical_shas": missing_hist_shas,
        "global_gate_errors": global_gate_errors,
        "track_a": None,
        "track_b": None,
        "overall_complete": False,
        "complete_5model_claim_permitted": False,
    }

    # 1. Track A 4-condition extension analysis (STRICT receipt-bound validation + fail-closed historical SHA + split integrity)
    pred_name = f"{Path(bn['evcap_checkpoint']).stem}_generated_captions.json".replace("train_", "eval_", 1)
    ta_paths = {
        "A1_T1V1": Path(bn["frozen_A1_pred"]),
        "A2_T7V1_REAL": Path(bn["frozen_T7V1_pred"]),
        "A3_SWAP_COH": Path(bn["original_d_track_a_preds"]["A3_SWAP_COH"]),
        "A4_SWAP_DISP": Path(bn["original_d_track_a_preds"]["A4_SWAP_DISP"]),
        "A7_REAL_DISP": e2_runtime_root / "formal" / "track_a_real_disp" / "eval_out" / pred_name,
    }
    ta_hist_sha_keys = {
        "A1_T1V1": "frozen_A1_pred",
        "A2_T7V1_REAL": "frozen_T7V1_pred",
    }
    rd_cap_path = man_dir / "TRACK_A_REAL_DISP_2990_CAP.json"
    rd_sims_path = man_dir / "TRACK_A_REAL_DISP_2990_SIMS.json"
    ext_rd_cap = read_json(rd_cap_path)
    expected_ta_keys = set(ext_rd_cap.keys())
    dev300 = {x.strip() for x in (d_man_dir / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    dev300_overlap = sum(1 for k in expected_ta_keys if Path(k).stem in dev300)
    heldout_count = len(expected_ta_keys) - dev300_overlap

    ta_missing: list[str] = list(global_gate_errors)
    ta_validation_details: dict[str, Any] = {}
    if len(expected_ta_keys) != 2990 or dev300_overlap != 300 or heldout_count != 2690:
        ta_missing.append(f"SPLIT_INTEGRITY_ERROR:total={len(expected_ta_keys)},dev300={dev300_overlap},heldout={heldout_count}")

    ta_formal_cap_paths = {
        "A3_SWAP_COH": d_man_dir / "TRACK_A_SWAP_COH_2990_CAP.json",
        "A4_SWAP_DISP": d_man_dir / "TRACK_A_SWAP_DISP_2990_CAP.json",
        "A7_REAL_DISP": rd_cap_path,
    }

    for arm, p in ta_paths.items():
        if not p.exists():
            ta_missing.append(f"MISSING:{arm}")
            ta_validation_details[arm] = {"passed": False, "errors": [f"MISSING_FILE:{p}"]}
            continue
        if allow_mock_fallback:
            ta_validation_details[arm] = {"passed": True, "mode": "MOCK_FALLBACK_ALLOWED"}
            continue
        is_hist = arm in ta_hist_sha_keys
        arm_errors: list[str] = []
        if is_hist:
            sha_k = ta_hist_sha_keys[arm]
            exp_sha = expected_hist_shas.get(sha_k)
            if not _is_hex64(exp_sha):
                arm_errors.append(f"MISSING_OR_INVALID_EXPECTED_HISTORICAL_SHA256:{sha_k}")
            else:
                obs_sha = sha256_lf_file(p)
                if obs_sha.lower() != str(exp_sha).lower():
                    arm_errors.append(f"HISTORICAL_SHA256_MISMATCH:{obs_sha}!={exp_sha}")
            val = validate_track_a_predictions(p, expected_keys=expected_ta_keys, require_real_backend=False)
            if not val["passed"]:
                arm_errors.extend(val.get("errors", []))
            if int(val.get("n_mock_rows", 0)) > 0:
                arm_errors.append(f"MOCK_CONTAMINATION_ROWS:{val['n_mock_rows']}")
        else:
            receipt_p = p.parent.parent / "run_receipt.json"
            if not receipt_p.exists() and (p.parent / "run_receipt.json").exists():
                receipt_p = p.parent / "run_receipt.json"
            exp_arm_git = str(e2_git_sha or "") if arm == "A7_REAL_DISP" else str(orig_d_git_sha or "")
            expected_receipt_arm = TRACK_A_FORMAL_RECEIPT_ARM_MAP[arm]
            val = validate_ext_track_a_formal_predictions(
                p,
                expected_keys=expected_ta_keys,
                receipt_path=receipt_p,
                expected_arm=expected_receipt_arm,
                expected_git_sha=exp_arm_git,
                expected_ext_cap_path=ta_formal_cap_paths[arm],
                expected_ext_sims_path=(rd_sims_path if arm == "A7_REAL_DISP" else None),
                require_sims_sha256=(arm == "A7_REAL_DISP"),
                expected_text_topn=7,
                expected_visual_topn=1,
                expected_smoke_limit=0,
            )
            if not val["passed"]:
                arm_errors.extend(val.get("errors", []))
        ta_validation_details[arm] = {"passed": len(arm_errors) == 0, "errors": arm_errors, "validator": val}
        if arm_errors:
            ta_missing.append(f"INVALID:{arm}:{','.join(arm_errors)}")

    if not ta_missing:
        ta_meta = read_json(d_man_dir / "TRACK_A_EXCHANGE_META_2990.json")
        rd_meta = read_json(man_dir / "TRACK_A_REAL_DISP_META_2990.json")
        arm_recs = {arm: read_json(p) for arm, p in ta_paths.items()}
        yt_map = {k: v.get("query_youtube_source_id", v["video_id"]) for k, v in rd_meta.items()}
        ta_res = analyze_track_a_real_disp_extension(
            arm_records=arm_recs,
            dev300_ids=dev300,
            track_a_meta=ta_meta,
            real_disp_meta=rd_meta,
            shown_caps_by_arm={"A7_REAL_DISP": {k: v[0] for k, v in ext_rd_cap.items()}},
            youtube_source_map=yt_map,
            allow_mock_fallback=(allow_mock_fallback if allow_cider_mock_fallback is None else allow_cider_mock_fallback),
            n_boot=n_boot,
        )
        ta_res["provenance_git_shas"] = provenance_record
        atomic_write_json(analysis_dir / "E2_TRACK_A_REAL_DISP_ANALYSIS.json", ta_res)
        summary["track_a"] = {
            "status": "ANALYZED",
            "path": str(analysis_dir / "E2_TRACK_A_REAL_DISP_ANALYSIS.json"),
            "validation": ta_validation_details,
        }
    else:
        summary["track_a"] = {
            "status": "PENDING_OR_INVALID_INPUTS",
            "missing_or_invalid": ta_missing,
            "validation": ta_validation_details,
        }

    # 2. Track B 4-condition extension analysis (fail-closed manifests + historical SHA + provenance git SHA + zero-dup merge)
    tb_items = read_jsonl(man_dir / "EREAL_REAL_DISP_600_MANIFEST.jsonl")
    expected_tb_ids = {str(it["item_id"]) for it in tb_items}
    tb_gt_map = {str(it["item_id"]): str(it["correct_presented_letter"]).strip().upper() for it in tb_items}
    expected_all18_conds = (
        tuple(TRACK_B_HISTORICAL_CONDITIONS) + tuple(TRACK_B_SWAP_CONDITIONS) + tuple(REAL_DISP_TRACK_B_CONDITIONS)
    )
    expected_all18_count = len(expected_tb_ids) * len(expected_all18_conds)

    preds_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    missing_by_model: dict[str, list[str]] = {}
    tb_validation_by_model: dict[str, Any] = {}

    for mkey in TRACK_B_ALL5_MODELS:
        hist_p = Path(bn["frozen_ereal_preds"][mkey])
        if mkey in ("videollama", "mistral", "qwen35_9b"):
            swap_p = Path(bn["original_d_track_b_preds"][mkey])
            swap_exp_git = str(orig_d_git_sha or "")
        else:
            swap_p = e1_runtime_root / "formal" / f"e1_track_b_{mkey}" / "predictions.jsonl"
            swap_exp_git = str(e1_git_sha or "")
        rd_p = e2_runtime_root / "formal" / f"track_b_real_disp_{mkey}" / "predictions.jsonl"
        rd_exp_git = str(e2_git_sha or "")

        miss: list[str] = list(global_gate_errors)
        m_vals: dict[str, Any] = {}
        for lbl, p, exp_conds, is_hist, exp_git in (
            ("historical_ereal", hist_p, TRACK_B_HISTORICAL_CONDITIONS, True, None),
            ("swap_coh_disp", swap_p, TRACK_B_SWAP_CONDITIONS, False, swap_exp_git),
            ("real_disp", rd_p, REAL_DISP_TRACK_B_CONDITIONS, False, rd_exp_git),
        ):
            if not p.exists():
                miss.append(f"MISSING:{lbl}")
                m_vals[lbl] = {"passed": False, "errors": [f"MISSING_FILE:{p}"]}
                continue
            if allow_mock_fallback:
                m_vals[lbl] = {"passed": True, "mode": "MOCK_FALLBACK_ALLOWED"}
                continue
            errs: list[str] = []
            if is_hist:
                sha_k = f"frozen_ereal_{mkey}"
                exp_sha = expected_hist_shas.get(sha_k)
                if not _is_hex64(exp_sha):
                    errs.append(f"MISSING_OR_INVALID_EXPECTED_HISTORICAL_SHA256:{sha_k}")
                else:
                    obs_sha = sha256_lf_file(p)
                    if obs_sha.lower() != str(exp_sha).lower():
                        errs.append(f"HISTORICAL_SHA256_MISMATCH:{obs_sha}!={exp_sha}")
            val = validate_ext_track_b_predictions(
                p,
                model_key=mkey,
                expected_item_ids=expected_tb_ids,
                expected_conditions=exp_conds,
                correct_letter_by_item=tb_gt_map,
                require_real_backend=True,
                expected_git_sha=exp_git,
                min_parse_rate=min_parse_rate,
                reject_mock=True,
            )
            if not val["passed"]:
                errs.extend(val.get("errors", []))
            m_vals[lbl] = {"passed": len(errs) == 0, "errors": errs, "validator": val}
            if errs:
                miss.append(f"INVALID:{lbl}:{','.join(errs)}")

        if miss:
            missing_by_model[mkey] = miss
            tb_validation_by_model[mkey] = m_vals
            continue

        # Merge strictly with ZERO silent overwrite on duplicate (item_id, condition) keys!
        pmap: dict[tuple[str, str], dict[str, Any]] = {}
        dup_merge_keys: list[str] = []
        for lbl, p in (("historical_ereal", hist_p), ("swap_coh_disp", swap_p), ("real_disp", rd_p)):
            for r in read_jsonl(p):
                key = (str(r["item_id"]), str(r["condition"]))
                if key in pmap:
                    dup_merge_keys.append(f"{lbl}:{key[0]}:{key[1]}")
                    continue
                pmap[key] = r

        if dup_merge_keys or len(pmap) != expected_all18_count:
            err_msg = (
                f"MERGE_INTEGRITY_FAILED:dups={len(dup_merge_keys)},keys={len(pmap)}!={expected_all18_count}"
            )
            missing_by_model[mkey] = [err_msg]
            m_vals["merge"] = {"passed": False, "errors": [err_msg], "sample_dups": dup_merge_keys[:5]}
            tb_validation_by_model[mkey] = m_vals
            continue

        m_vals["merge"] = {"passed": True, "n_unique_keys": len(pmap)}
        tb_validation_by_model[mkey] = m_vals
        preds_by_model[mkey] = pmap

    all5_analyzed = (set(preds_by_model.keys()) == set(TRACK_B_ALL5_MODELS))
    if preds_by_model:
        tb_res = analyze_track_b_real_disp_extension(
            manifest_items=tb_items,
            predictions_by_model=preds_by_model,
            models_to_evaluate=list(preds_by_model.keys()),
            is_mock=allow_mock_fallback,
            n_boot=n_boot,
        )
        tb_res["scope"] = "COMPLETE_ALL5_MODELS" if all5_analyzed else "PARTIAL_SCOPED_SUBSET_ONLY"
        tb_res["complete_5model_claim_permitted"] = all5_analyzed
        tb_res["provenance_git_shas"] = provenance_record
        atomic_write_json(analysis_dir / "E2_TRACK_B_REAL_DISP_ANALYSIS.json", tb_res)
        summary["track_b"] = {
            "status": "ANALYZED" if all5_analyzed else "ANALYZED_PARTIAL_SCOPED",
            "complete_5model_claim_permitted": all5_analyzed,
            "models_analyzed": list(preds_by_model.keys()),
            "models_pending": missing_by_model,
            "validation": tb_validation_by_model,
            "path": str(analysis_dir / "E2_TRACK_B_REAL_DISP_ANALYSIS.json"),
        }
    else:
        summary["track_b"] = {
            "status": "PENDING_OR_INVALID_INPUTS",
            "complete_5model_claim_permitted": False,
            "models_analyzed": [],
            "models_pending": missing_by_model,
            "validation": tb_validation_by_model,
        }

    ta_ok = summary["track_a"]["status"] == "ANALYZED"
    summary["overall_complete"] = bool(ta_ok and all5_analyzed)
    summary["complete_5model_claim_permitted"] = bool(all5_analyzed)
    atomic_write_json(analysis_dir / "E2_UNIFIED_ANALYSIS_SUMMARY.json", summary)
    return summary


def run_full_cpu_mock_e2e(
    *,
    repo_root: Path,
    ext_root: Path,
    tmp_runtime: Path,
) -> dict[str, Any]:
    """Deterministic full CPU end-to-end mock verification of E1 + E2 Track A + E2 Track B + Analysis."""
    import random

    rng = random.Random(20261205)
    t0 = time.time()
    man_dir = ext_root / "manifests"
    d_man_dir = repo_root / "research/uarcap_direction_d/manifests"
    d7_cap = read_json(repo_root / "external/external_test_d7_cap.json")
    rd_cap = read_json(man_dir / "TRACK_A_REAL_DISP_2990_CAP.json")
    ta_meta = read_json(d_man_dir / "TRACK_A_EXCHANGE_META_2990.json")
    rd_meta = read_json(man_dir / "TRACK_A_REAL_DISP_META_2990.json")
    dev300 = {x.strip() for x in (d_man_dir / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    tb_items = read_jsonl(man_dir / "EREAL_REAL_DISP_600_MANIFEST.jsonl")

    # 1. Manifest checksum verification
    man_sha = verify_extension_manifest_checksums(ext_root)
    assert man_sha["passed"], f"Manifest checksums failed: {man_sha}"

    # 2. Mock Track A 5-arm predictions (2,990 videos each) & analyze
    keys_2990 = sorted(d7_cap.keys())
    arm_recs: dict[str, list[dict[str, Any]]] = {}
    for arm in ("A1_T1V1", "A2_T7V1_REAL", "A3_SWAP_COH", "A4_SWAP_DISP", "A7_REAL_DISP"):
        recs = []
        for idx, k in enumerate(keys_2990):
            base_cap = d7_cap[k][0][0]
            pred = base_cap if (idx % 3 != 0 or arm in ("A1_T1V1", "A7_REAL_DISP")) else "a person doing something"
            recs.append({"image_name": k, "captions": [base_cap, d7_cap[k][0][1]], "prediction": pred})
        arm_recs[arm] = recs

    ta_mock_out = tmp_runtime / "mock_track_a_real_disp.json"
    atomic_write_json(ta_mock_out, arm_recs["A7_REAL_DISP"])
    ta_val = validate_track_a_predictions(ta_mock_out, expected_keys=set(keys_2990), require_real_backend=False)
    assert ta_val["passed"], f"Mock TA validation failed: {ta_val}"

    ta_analysis = analyze_track_a_real_disp_extension(
        arm_records=arm_recs,
        dev300_ids=dev300,
        track_a_meta=ta_meta,
        real_disp_meta=rd_meta,
        shown_caps_by_arm={"A7_REAL_DISP": {k: v[0] for k, v in rd_cap.items()}},
        youtube_source_map={k: v["query_youtube_source_id"] for k, v in rd_meta.items()},
        allow_mock_fallback=True,
        n_boot=200,
    )

    # 3. Mock Track B 5-model predictions (S1 + R6 + SWAP_COH + SWAP_DISP + REAL_DISP) & analyze
    all_conds = (
        "S1_NEU", "S1_NEG",
        "R6_NEU_TOP1", "R6_NEG_TOP1", "R6_NEU_TOP7", "R6_NEG_TOP7",
        "SWAP_COH_NEU_TOP1", "SWAP_COH_NEG_TOP1", "SWAP_COH_NEU_TOP7", "SWAP_COH_NEG_TOP7",
        "SWAP_DISP_NEU_TOP1", "SWAP_DISP_NEG_TOP1", "SWAP_DISP_NEU_TOP7", "SWAP_DISP_NEG_TOP7",
        "REAL_DISP_NEU_TOP1", "REAL_DISP_NEG_TOP1", "REAL_DISP_NEU_TOP7", "REAL_DISP_NEG_TOP7",
    )
    expected_tb_ids = {it["item_id"] for it in tb_items}
    tb_gt_map = {it["item_id"]: it["correct_presented_letter"] for it in tb_items}
    preds_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    tb_val_by_model: dict[str, Any] = {}
    for mkey in TRACK_B_ALL5_MODELS:
        pmap: dict[tuple[str, str], dict[str, Any]] = {}
        rd_rows: list[dict[str, Any]] = []
        for it in tb_items:
            iid = it["item_id"]
            gt = it["correct_presented_letter"]
            wrong_letters = [l for l in ("A", "B", "C", "D") if l != gt]
            for c in all_conds:
                p_corr = 0.80 if "NEU" in c else (0.55 if c == "S1_NEG" else 0.62)
                is_c = rng.random() < p_corr
                pred_l = gt if is_c else wrong_letters[0]
                row = {
                    "item_id": iid,
                    "condition": c,
                    "model_id": TRACK_B_MODEL_IDS.get(mkey, EXT_TRACK_B_MODEL_IDS.get(mkey, mkey)),
                    "parsed_letter": pred_l,
                    "is_correct": bool(is_c),
                    "ok": True,
                    "error": None,
                }
                pmap[(iid, c)] = row
                if c.startswith("REAL_DISP_"):
                    rd_rows.append(row)
        preds_by_model[mkey] = pmap
        rd_out_p = tmp_runtime / f"mock_real_disp_{mkey}.jsonl"
        atomic_write_jsonl(rd_out_p, rd_rows)
        val_m = validate_ext_track_b_predictions(
            rd_out_p,
            model_key=mkey,
            expected_item_ids=expected_tb_ids,
            expected_conditions=REAL_DISP_TRACK_B_CONDITIONS,
            correct_letter_by_item=tb_gt_map,
            require_real_backend=False,
            min_parse_rate=0.98,
        )
        assert val_m["passed"], f"Mock TB validation failed for {mkey}: {val_m}"
        tb_val_by_model[mkey] = {"n_rows": val_m["n_rows"], "passed": val_m["passed"]}

    tb_analysis = analyze_track_b_real_disp_extension(
        manifest_items=tb_items,
        predictions_by_model=preds_by_model,
        models_to_evaluate=TRACK_B_ALL5_MODELS,
        is_mock=True,
        n_boot=200,
    )

    return {
        "status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "manifest_checksums_passed": man_sha["passed"],
        "track_a_mock_validation": {"n_rows": ta_val["n_rows"], "passed": ta_val["passed"]},
        "track_a_mock_n_heldout": ta_analysis["n_videos_heldout_test2690"],
        "track_a_mock_holm2_keys": sorted(ta_analysis["extension_holm2_family"].keys()),
        "track_b_mock_validations": tb_val_by_model,
        "track_b_mock_models_analyzed": tb_analysis["models_evaluated"],
        "track_b_mock_holm_families": sorted(tb_analysis["holm_families"].keys()),
    }
