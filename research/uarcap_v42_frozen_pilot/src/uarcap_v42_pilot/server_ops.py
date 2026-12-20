"""Stage 7: Complete Real Gated Server Operations with Cryptographic Receipt Verification & Zero Placeholders.

All 7 operational entrypoints execute real end-to-end logic (NO placeholder `READY_FOR_*` stubs):
1. `op_inspect_assets`: CPU read-only inspection of server assets + `search.py` AST/SHA contract check.
2. `op_prepare_isolation`: `--plan-only` resource planner OR real `run_source_isolation_audit(...)`.
3. `op_build_cohort_chain`: real `build_frozen_pilot_cohort(...)` + `build_compliant_nested_chain(...)` with full persisted manifests.
4. `op_validate_assets`: cryptographic verification of protocol SHA, work_dir, code_version, receipt SHAs, on-disk artifact SHAs, and frozen generator config.
5. `op_gpu_acceptance`: acquires continuous budget ledger + shared GPU lock and executes real G1-G7 via `run_gpu_acceptance_suite(...)`.
6. `op_run_frozen_pilot`: verifies full cryptographic chain (incl. `GPU_ACCEPTANCE_PASS` & `N=128` in production), resumes the SAME continuous budget ledger, calibrates `budget_B` & `tau` reward-free, assembles real production backends, and executes `run_frozen_pilot_execution(...)`.
7. `op_collect_results`: persists ALL receipts, cohort/chain summaries, per-source ledger, resource ledger, decision summary, and `SHA256SUMS.txt`.
"""

from __future__ import annotations

import contextlib
import gc
import math
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, read_json, sha256_file, sha256_json, sha256_text, utc_now_iso
from .cohort_chain import build_compliant_nested_chain, build_frozen_pilot_cohort
from .data_isolation import (
    IsolationAuditResult,
    NearDuplicateGraph,
    STATUS_DATA_ISOLATION_BLOCKED,
    STATUS_ISOLATION_VERIFIED,
    load_videoufo_csv_streaming,
    plan_media_fingerprint_scan,
    run_source_isolation_audit,
)
from .exact_pl_gradient import calibrate_tau_no_reward
from .generator_interface import (
    ExactNewlineAwareLocalTokenizer,
    FrozenGeneratorConfig,
    ORIGINAL_PRODUCTION_PROMPT_SHA256,
    ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
    calibrate_budget_B_no_reward,
)
from .pilot_runner import PilotResourceGuard, run_frozen_pilot_execution
from .protocol import (
    CHAIN_LEVELS,
    FROZEN_DECISION_SHA256,
    LOW_RANK_R,
    MAX_ALLOCATED_GIB,
    MAX_ELAPSED_SECONDS,
    MAX_LOGICAL_GENERATIONS,
    MAX_PHYSICAL_GENERATION_ATTEMPTS,
    N_CALIBRATION_SOURCES,
    N_PILOT_SOURCES,
    SEED_FACTOR_INIT,
    SLATE_K,
    default_generator_freeze_candidate_path,
    default_server_paths_config,
    load_frozen_protocol,
)
from .server_backends import (
    CODE_VERSION_TAG,
    ContinuousBudgetLedger,
    DEFAULT_SHARED_GPU_LOCK_PATH,
    RealServerEVCapGenerationBackend,
    RealServerPTBCIDErScorer,
    RealServerXCLIPRetrievalBackend,
    SharedGPULockGuard,
    inspect_search_py_contract,
    resolve_verified_qformer_cache_path,
    run_gpu_acceptance_suite,
)
from .xclip_differentiable import TinyNumpyXCLIPConditioner, init_frozen_low_rank_factors, standardize_factor_gradient


class GateBlockedError(RuntimeError):
    """Raised when a mandatory prerequisite gate is missing, tampered, mismatched, or unauthorized."""


def _receipt_path(work_dir: Path, name: str) -> Path:
    return work_dir / "receipts" / name


def _seal_receipt(body: dict[str, Any]) -> dict[str, Any]:
    clean = {k: v for k, v in body.items() if k != "receipt_sha256"}
    clean["receipt_sha256"] = sha256_json(clean)
    return clean


def verify_sealed_receipt(
    work_dir: Path,
    filename: str,
    *,
    expected_status: str | None = None,
    gate_label: str = "RECEIPT",
) -> dict[str, Any]:
    """Cryptographically verify receipt existence, `receipt_sha256`, `work_dir`, `code_version`, and `frozen_protocol_sha256`."""
    rp = _receipt_path(work_dir, filename)
    if not rp.exists():
        raise GateBlockedError(f"GATE_BLOCKED ({gate_label}): required receipt missing: {rp}")
    rec = read_json(rp)
    recorded_sha = rec.get("receipt_sha256")
    if not recorded_sha:
        raise GateBlockedError(f"RECEIPT_INTEGRITY_ERROR ({gate_label}): {filename} missing cryptographic receipt_sha256")
    body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    computed_sha = sha256_json(body)
    if computed_sha != recorded_sha:
        raise GateBlockedError(
            f"RECEIPT_INTEGRITY_ERROR ({gate_label}): {filename} tampered! "
            f"recorded={recorded_sha[:12]} vs computed={computed_sha[:12]}"
        )
    if rec.get("frozen_protocol_sha256") != FROZEN_DECISION_SHA256:
        raise GateBlockedError(f"RECEIPT_INTEGRITY_ERROR ({gate_label}): protocol SHA mismatch in {filename}")
    if rec.get("code_version") != CODE_VERSION_TAG:
        raise GateBlockedError(
            f"RECEIPT_INTEGRITY_ERROR ({gate_label}): code_version mismatch in {filename} "
            f"(got {rec.get('code_version')!r}, expected {CODE_VERSION_TAG!r})"
        )
    expected_wd = str(work_dir.resolve())
    if rec.get("work_dir") != expected_wd:
        raise GateBlockedError(
            f"RECEIPT_INTEGRITY_ERROR ({gate_label}): cross-directory receipt reuse blocked "
            f"(receipt work_dir={rec.get('work_dir')!r} != current {expected_wd!r})"
        )
    if expected_status is not None and rec.get("status") != expected_status:
        raise GateBlockedError(
            f"GATE_BLOCKED ({gate_label}): expected {filename} status={expected_status!r}, got {rec.get('status')!r} "
            f"(blockers={rec.get('blockers', [])})"
        )
    return rec


def load_verified_generator_config(generator_freeze_json: str | Path) -> tuple[FrozenGeneratorConfig, str]:
    p = Path(generator_freeze_json)
    if not p.exists():
        raise GateBlockedError(f"CONFIG_FREEZE_REQUIRED: missing generator freeze file {p}")
    raw = read_json(p)
    if raw.get("freeze_status") != "FROZEN_VERIFIED":
        raise GateBlockedError(
            f"CONFIG_FREEZE_REQUIRED: generator freeze status is {raw.get('freeze_status')!r} (must be FROZEN_VERIFIED)"
        )
    spec = raw.get("canonical_profile_spec", raw)
    cfg = FrozenGeneratorConfig(
        freeze_status=str(raw["freeze_status"]),
        profile_id=str(spec["profile_id"]),
        prompt_template=str(spec["prompt_template_exact"]),
        prompt_template_sha256=str(spec["prompt_template_sha256"]),
        decoder_engine=str(spec["decoder_engine"]),
        beam_width=int(spec["beam_width"]),
        max_num_frames=int(spec["max_num_frames"]),
        do_sample=bool(spec.get("do_sample", False)),
        seed=int(spec.get("seed", 42)),
        precision_mode=str(spec["precision_mode"]),
        context_window_tokens=int(spec["context_window_tokens"]),
        decode_reserve_tokens=int(spec["decode_reserve_tokens"]),
        visual_tokens=int(spec.get("visual_tokens_count", 32)),
        bos_tokens=int(spec.get("bos_tokens_count", 1)),
        checkpoint_sha256=str(spec["checkpoint_sha256"]),
        full_model_weights_sha256=str(spec["full_model_weights_sha256"]),
        tokenizer_sha256=str(spec["tokenizer_sha256"]),
        search_py_sha256=str(spec["search_py_sha256"]) if spec.get("search_py_sha256") else None,
    )
    cfg.assert_frozen_for_pilot()
    return cfg, sha256_file(p)


# ---------------------------------------------------------------------------
# Entry 1: inspect-assets
# ---------------------------------------------------------------------------

def op_inspect_assets(
    *,
    work_dir: str | Path,
    server_paths_json: str | Path | None = None,
    hash_large_files: bool = False,
) -> dict[str, Any]:
    """Read-only CPU asset inspection + `evcap_external/search.py` decoder contract verification."""
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    binding = load_frozen_protocol()
    cfg_path = Path(server_paths_json) if server_paths_json else default_server_paths_config()
    cfg = read_json(cfg_path)

    checks: list[dict[str, Any]] = []
    missing_paths: list[str] = []
    sha_mismatches: list[str] = []

    def _check_file(label: str, path_str: str | None, expected_sha: str | None = None, is_large: bool = False) -> None:
        if not path_str:
            return
        p = Path(path_str)
        exists = p.exists()
        size = p.stat().st_size if exists and p.is_file() else None
        actual_sha = None
        match = None
        if exists and p.is_file() and (not is_large or hash_large_files):
            actual_sha = sha256_file(p)
            if expected_sha:
                match = (actual_sha == expected_sha)
                if not match:
                    sha_mismatches.append(f"{label}: expected {expected_sha}, got {actual_sha}")
        if not exists:
            missing_paths.append(f"{label}:{path_str}")
        checks.append(
            {
                "label": label,
                "path": path_str,
                "exists": exists,
                "size_bytes": size,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "sha256_match": match,
            }
        )

    xc = cfg.get("xclip", {})
    _check_file("xclip_checkpoint", xc.get("checkpoint_path"), xc.get("checkpoint_sha256"), is_large=True)
    repo_dir = xc.get("repo_dir", "")
    for rel, exp_sha in xc.get("source_sha256", {}).items():
        _check_file(f"xclip_src:{rel}", str(Path(repo_dir) / rel) if repo_dir else None, exp_sha, is_large=False)

    ft = cfg.get("features", {})
    _check_file("q_train_split1683", ft.get("q_train_split1683_path"), ft.get("q_train_split1683_sha256"), is_large=False)
    _check_file("I_train_split1683", ft.get("I_train_split1683_path"), ft.get("I_train_split1683_sha256"), is_large=True)
    _check_file("ids_train_split1683", ft.get("ids_train_split1683_path"), ft.get("ids_train_split1683_sha256"), is_large=False)
    _check_file("E_videoufo", ft.get("E_videoufo_path"), ft.get("E_videoufo_sha256"), is_large=True)
    _check_file("E_videoufo_ids", ft.get("E_videoufo_ids_path"), None, is_large=False)
    _check_file("videoufo_csv", ft.get("videoufo_csv_path"), None, is_large=True)
    _check_file("source_split_manifest", ft.get("source_split_manifest_path"), ft.get("source_split_manifest_sha256"), is_large=False)
    _check_file("references_json", ft.get("references_json_path"), ft.get("references_json_sha256"), is_large=False)

    ev = cfg.get("evcap", {})
    _check_file("evcap_model_file", ev.get("model_file_path"), ev.get("model_file_sha256"), is_large=False)
    _check_file("evcap_search_py", ev.get("search_file_path"), None, is_large=False)
    _check_file("evcap_checkpoint", ev.get("checkpoint_path"), ev.get("checkpoint_sha256"), is_large=True)
    _check_file("production_prompt_file", ev.get("production_prompt_file_path"), ev.get("production_prompt_file_sha256"), is_large=False)

    search_contract = inspect_search_py_contract(ev["search_file_path"]) if ev.get("search_file_path") else {"exists": False}

    status = "ASSETS_PRESENT_STATIC" if (not missing_paths and not sha_mismatches) else "ASSETS_MISSING_OR_MISMATCH"
    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_inspect_assets_receipt_v2",
            "generated_at_utc": utc_now_iso(),
            "status": status,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": binding.decision_sha256,
            "server_paths_config": str(cfg_path),
            "n_checked": len(checks),
            "n_missing": len(missing_paths),
            "n_sha_mismatches": len(sha_mismatches),
            "missing_paths": missing_paths,
            "sha_mismatches": sha_mismatches,
            "search_py_contract": search_contract,
            "checks": checks,
            "gpu_used": False,
            "v3_touched": False,
        }
    )
    atomic_write_json(_receipt_path(wd, "receipt_inspect_assets.json"), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Entry 2: prepare-isolation (Real Plan-Only OR Real Full CPU Audit!)
# ---------------------------------------------------------------------------

def op_prepare_isolation(
    *,
    work_dir: str | Path,
    plan_only: bool = False,
    media_manifest_json: str | Path | None = None,
    inputs_json: str | Path | None = None,
    server_paths_json: str | Path | None = None,
    fingerprints_json: str | Path | None = None,
    require_eval_media_coverage: bool = False,
    require_per_clip_coverage_for_multiclip: bool = False,
    target_large_clips: int = 500000,
) -> dict[str, Any]:
    """Execute `--plan-only` media scan estimate OR real `run_source_isolation_audit(...)`.

    - `--plan-only`: estimates local media availability, disk size, and CPU time into `receipt_isolation_plan.json`
      without falsely overwriting an audit receipt or unconditionally returning pass/block.
    - Full audit: loads real query/eval/donor/fingerprint records (from `--inputs-json` or server paths),
      invokes `run_source_isolation_audit(...)`, persists `isolation_audit_full.json` and sealed
      `receipt_isolation_audit.json` (`ISOLATION_VERIFIED` iff all requirements pass, else `DATA_ISOLATION_BLOCKED`).
    """
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    binding = load_frozen_protocol()

    if plan_only:
        media_list = read_json(media_manifest_json) if media_manifest_json else []
        plan = plan_media_fingerprint_scan(media_list)
        plan_receipt = _seal_receipt(
            {
                "schema_version": "uarcap_v42_isolation_plan_receipt_v1",
                "generated_at_utc": utc_now_iso(),
                "status": "PLAN_ONLY_COMPLETED",
                "code_version": CODE_VERSION_TAG,
                "work_dir": str(wd.resolve()),
                "frozen_protocol_sha256": binding.decision_sha256,
                "media_scan_plan": plan,
                "gpu_used": False,
                "v3_touched": False,
            }
        )
        atomic_write_json(_receipt_path(wd, "receipt_isolation_plan.json"), plan_receipt)
        return plan_receipt

    # Full real CPU source-isolation audit
    if inputs_json is not None:
        inp = read_json(inputs_json)
        query_records = inp["query_records"]
        eval_source_keys = inp.get("eval_source_keys", [])
        donor_rows = inp["donor_rows"]
        e_ids = inp["e_ids"]
        e_shape = tuple(inp["e_shape"])
        q_fps = inp.get("query_fingerprints", {})
        e_fps = inp.get("eval_fingerprints", {})
        d_fps = inp.get("donor_fingerprints", {})
        dc_fps = inp.get("donor_clip_fingerprints", {})
        same_pairs = [tuple(x) for x in inp.get("explicit_same_source_pairs", [])]
        nd_pairs = [tuple(x) for x in inp.get("explicit_near_dup_pairs", [])]
        target_large_clips = int(inp.get("target_large_clips", target_large_clips))
    else:
        cfg_path = Path(server_paths_json) if server_paths_json else default_server_paths_config()
        cfg = read_json(cfg_path)
        ft = cfg["features"]
        manifest_path = Path(ft["source_split_manifest_path"])
        csv_path = Path(ft["videoufo_csv_path"])
        e_ids_path = Path(ft["E_videoufo_ids_path"])
        if not (manifest_path.exists() and csv_path.exists() and e_ids_path.exists()):
            missing = [str(p) for p in (manifest_path, csv_path, e_ids_path) if not p.exists()]
            blocked = _seal_receipt(
                {
                    "schema_version": "uarcap_v42_isolation_audit_receipt_v2",
                    "generated_at_utc": utc_now_iso(),
                    "status": STATUS_DATA_ISOLATION_BLOCKED,
                    "code_version": CODE_VERSION_TAG,
                    "work_dir": str(wd.resolve()),
                    "frozen_protocol_sha256": binding.decision_sha256,
                    "blockers": [f"MISSING_REQUIRED_SERVER_ISOLATION_INPUTS:{missing}"],
                    "audit_sha256": sha256_json({"missing": missing}),
                    "gpu_used": False,
                }
            )
            atomic_write_json(_receipt_path(wd, "receipt_isolation_audit.json"), blocked)
            return blocked

        sm = read_json(manifest_path)
        v2c = sm.get("video_to_cluster", {})

        # Merged from SERVER_COMPATIBILITY_FIXES.diff (db8c33c):
        # Real server SOURCE_SPLIT_MANIFEST uses `splits_videos`; unit-test fixtures use `splits.<name>.videos`.
        def _split_videos(sm_obj: Mapping[str, Any], split_name: str) -> list[str]:
            legacy = sm_obj.get("splits")
            if isinstance(legacy, dict) and split_name in legacy:
                obj = legacy.get(split_name, {})
                if isinstance(obj, dict):
                    return list(obj.get("videos", []))
                if isinstance(obj, list):
                    return list(obj)
            vv = sm_obj.get("splits_videos", {})
            return list(vv.get(split_name, [])) if isinstance(vv, dict) else []

        split_names = (
            list(sm.get("splits", {}).keys())
            if isinstance(sm.get("splits"), dict)
            else list(sm.get("splits_videos", {}).keys())
        )
        train_vids = _split_videos(sm, "train_512")
        query_records = [{"video_id": str(v), "source_key": v2c.get(str(v))} for v in train_vids]
        eval_source_keys = []
        for split_name in split_names:
            if split_name not in {"train_512", "reserve_train_pool"}:
                for v in _split_videos(sm, split_name):
                    if str(v) in v2c:
                        eval_source_keys.append(v2c[str(v)])
        donor_rows = load_videoufo_csv_streaming(csv_path)
        e_ids = [ln.strip() for ln in e_ids_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        e_shape = tuple(ft.get("E_videoufo_shape", [len(e_ids), 512]))
        fp_data = read_json(fingerprints_json) if fingerprints_json and Path(fingerprints_json).exists() else {}
        q_fps = fp_data.get("query_fingerprints", {})
        e_fps = fp_data.get("eval_fingerprints", {})
        d_fps = fp_data.get("donor_fingerprints", {})
        dc_fps = fp_data.get("donor_clip_fingerprints", {})
        same_pairs = [tuple(x) for x in fp_data.get("explicit_same_source_pairs", [])]
        nd_pairs = [tuple(x) for x in fp_data.get("explicit_near_dup_pairs", [])]

    audit_res = run_source_isolation_audit(
        query_records=query_records,
        eval_source_keys=eval_source_keys,
        donor_rows=donor_rows,
        e_ids=e_ids,
        e_shape=(int(e_shape[0]), int(e_shape[1])),
        query_fingerprints=q_fps,
        eval_fingerprints=e_fps,
        donor_fingerprints=d_fps,
        donor_clip_fingerprints=dc_fps,
        explicit_same_source_pairs=same_pairs,
        explicit_near_dup_pairs=nd_pairs,
        require_donor_media_coverage=True,
        require_eval_media_coverage=require_eval_media_coverage,
        require_per_clip_coverage_for_multiclip=require_per_clip_coverage_for_multiclip,
        target_large_clips_feasibility=target_large_clips,
    )

    # Persist full audit artifact (used downstream by `build-cohort-chain`)
    full_artifact = {
        "summary": audit_res.to_summary_dict(),
        "compliant_donor_sources": audit_res.compliant_donor_sources,
        "excluded_donor_sources": audit_res.excluded_donor_sources,
        "excluded_clip_ids": audit_res.excluded_clip_ids,
        "source_to_component": audit_res.near_dup_graph.source_to_component,
        "component_to_sources": audit_res.near_dup_graph.component_to_sources,
        "same_source_edges": audit_res.near_dup_graph.same_source_edges,
        "near_dup_edges": audit_res.near_dup_graph.near_dup_edges,
        "unknown_items": audit_res.near_dup_graph.unknown_items,
        "graph_sha256": audit_res.near_dup_graph.graph_sha256,
        "audit_sha256": audit_res.audit_sha256,
        "status": audit_res.status,
    }
    full_path = wd / "artifacts" / "isolation_audit_full.json"
    atomic_write_json(full_path, full_artifact)
    full_sha = sha256_file(full_path)

    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_isolation_audit_receipt_v2",
            "generated_at_utc": utc_now_iso(),
            "status": audit_res.status,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": binding.decision_sha256,
            "blockers": audit_res.blockers,
            "audit_sha256": audit_res.audit_sha256,
            "full_artifact_path": str(full_path),
            "full_artifact_sha256": full_sha,
            "state_counts_query": audit_res.state_counts_query,
            "state_counts_eval": audit_res.state_counts_eval,
            "state_counts_donor": audit_res.state_counts_donor,
            "n_compliant_donor_sources": len(audit_res.compliant_donor_sources),
            "n_excluded_donor_sources": len(audit_res.excluded_donor_sources),
            "n_excluded_clip_ids": len(audit_res.excluded_clip_ids),
            "scalability_stats": audit_res.scalability_stats,
            "clip_coverage_audit": audit_res.clip_coverage_audit,
            "gpu_used": False,
            "v3_touched": False,
        }
    )
    atomic_write_json(_receipt_path(wd, "receipt_isolation_audit.json"), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Entry 3: build-cohort-chain (Real `build_frozen_pilot_cohort` + `build_compliant_nested_chain`!)
# ---------------------------------------------------------------------------

def _rehydrate_isolation_result(full_art: Mapping[str, Any]) -> IsolationAuditResult:
    graph = NearDuplicateGraph(
        source_to_component=dict(full_art["source_to_component"]),
        component_to_sources=dict(full_art["component_to_sources"]),
        same_source_edges=[tuple(x) for x in full_art.get("same_source_edges", [])],
        near_dup_edges=[tuple(x) for x in full_art.get("near_dup_edges", [])],
        unknown_items=list(full_art.get("unknown_items", [])),
        graph_sha256=str(full_art["graph_sha256"]),
    )
    s = full_art["summary"]
    return IsolationAuditResult(
        status=str(full_art["status"]),
        blockers=list(s.get("blockers", [])),
        query_states={},
        eval_states={},
        donor_states={},
        state_counts_query=dict(s.get("state_counts_query", {})),
        state_counts_eval=dict(s.get("state_counts_eval", {})),
        state_counts_donor=dict(s.get("state_counts_donor", {})),
        excluded_source_components=[],
        excluded_donor_sources=list(full_art["excluded_donor_sources"]),
        excluded_clip_ids=list(full_art["excluded_clip_ids"]),
        compliant_donor_sources=list(full_art["compliant_donor_sources"]),
        near_dup_graph=graph,
        csv_e_alignment=dict(s.get("csv_e_alignment", {})),
        text_multi_source_audit=dict(s.get("text_multi_source_audit", {})),
        scalability_stats=dict(s.get("scalability_stats", {})),
        clip_coverage_audit=dict(s.get("clip_coverage_audit", {})),
        audit_sha256=str(full_art["audit_sha256"]),
    )


def op_build_cohort_chain(
    *,
    work_dir: str | Path,
    inputs_json: str | Path | None = None,
    server_paths_json: str | Path | None = None,
    n_pilot: int = N_PILOT_SOURCES,
    n_calibration: int = N_CALIBRATION_SOURCES,
    target_levels: Sequence[int] = CHAIN_LEVELS,
) -> dict[str, Any]:
    """Cryptographically verify `ISOLATION_VERIFIED` and build real 128+8 cohort & 100K->500K nested chain."""
    wd = Path(work_dir)
    binding = load_frozen_protocol()
    iso_rec = verify_sealed_receipt(wd, "receipt_isolation_audit.json", expected_status=STATUS_ISOLATION_VERIFIED, gate_label="ISOLATION")

    full_path = Path(iso_rec["full_artifact_path"])
    if not full_path.exists() or sha256_file(full_path) != iso_rec["full_artifact_sha256"]:
        raise GateBlockedError("RECEIPT_INTEGRITY_ERROR: isolation_audit_full.json missing or SHA256 mismatch!")
    iso_res = _rehydrate_isolation_result(read_json(full_path))

    e_matrix: np.ndarray | None = None
    if inputs_json is not None:
        inp = read_json(inputs_json)
        train_videos = inp["query_records"]
        donor_rows = inp["donor_rows"]
        n_pilot = int(inp.get("n_pilot", n_pilot))
        n_calibration = int(inp.get("n_calibration", n_calibration))
        target_levels = tuple(int(x) for x in inp.get("target_levels", target_levels))
    else:
        cfg_path = Path(server_paths_json) if server_paths_json else default_server_paths_config()
        cfg = read_json(cfg_path)
        ft = cfg["features"]
        sm = read_json(ft["source_split_manifest_path"])
        v2c = sm.get("video_to_cluster", {})
        legacy = sm.get("splits")
        if isinstance(legacy, dict) and "train_512" in legacy:
            _obj = legacy.get("train_512", {})
            train_vids = list(_obj.get("videos", [])) if isinstance(_obj, dict) else list(_obj)
        else:
            train_vids = list(sm.get("splits_videos", {}).get("train_512", []))
        train_videos = [{"video_id": str(v), "source_key": v2c.get(str(v))} for v in train_vids]
        donor_rows = load_videoufo_csv_streaming(ft["videoufo_csv_path"])
        e_path = Path(ft["E_videoufo_path"])
        if e_path.exists():
            e_matrix = np.load(e_path, mmap_mode="r")

    cohort = build_frozen_pilot_cohort(
        train_videos=train_videos,
        isolation_audit=iso_res,
        n_pilot=n_pilot,
        n_calibration=n_calibration,
    )
    chain = build_compliant_nested_chain(
        donor_rows=donor_rows,
        isolation_audit=iso_res,
        target_levels=target_levels,
        e_matrix=e_matrix,
    )

    art_dir = wd / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    cohort_path = art_dir / "frozen_cohort_128_plus_8.json"
    atomic_write_json(cohort_path, cohort.to_dict())
    cohort_file_sha = sha256_file(cohort_path)

    # Build explicit small_membership_mask over large level's unique_texts for direct retrieval consumption
    level_keys = list(chain.levels.keys())
    small_lv = chain.levels[level_keys[0]]
    large_lv = chain.levels[level_keys[-1]]
    small_tids = {u["text_id"] for u in small_lv.unique_texts}
    small_membership_mask = [bool(u["text_id"] in small_tids) for u in large_lv.unique_texts]

    chain_full_payload = {
        "summary": chain.to_summary_dict(),
        "small_level_name": small_lv.level_name,
        "large_level_name": large_lv.level_name,
        "small_membership_mask": small_membership_mask,
        "large_unique_texts": large_lv.unique_texts,
        "levels_sources": {k: v.included_sources for k, v in chain.levels.items()},
    }
    chain_full_path = art_dir / "nested_chain_100k_500k.json"
    atomic_write_json(chain_full_path, chain_full_payload)
    chain_file_sha = sha256_file(chain_full_path)

    chain_summary_path = art_dir / "nested_chain_summary.json"
    atomic_write_json(chain_summary_path, chain.to_summary_dict())

    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_cohort_chain_receipt_v2",
            "generated_at_utc": utc_now_iso(),
            "status": "COHORT_CHAIN_FROZEN",
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": binding.decision_sha256,
            "isolation_audit_sha256": iso_res.audit_sha256,
            "n_pilot_sources": len(cohort.pilot_sources),
            "n_calibration_sources": len(cohort.calibration_sources),
            "cohort_sha256": cohort.cohort_sha256,
            "cohort_file_path": str(cohort_path),
            "cohort_file_sha256": cohort_file_sha,
            "chain_sha256": chain.chain_sha256,
            "chain_file_path": str(chain_full_path),
            "chain_file_sha256": chain_file_sha,
            "chain_summary_path": str(chain_summary_path),
            "nesting_verified": chain.nesting_verified,
            "relative_order_verified": chain.relative_order_verified,
            "embedding_equivalence_verified": chain.embedding_equivalence_verified,
            "level_stats": {
                k: {
                    "n_sources": v.n_sources,
                    "n_clips": v.n_clips,
                    "n_unique_texts": v.n_unique_texts,
                    "level_sha256": v.level_sha256,
                }
                for k, v in chain.levels.items()
            },
            "gpu_used": False,
            "v3_touched": False,
        }
    )
    atomic_write_json(_receipt_path(wd, "receipt_cohort_chain.json"), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Entry 4: validate-assets (Cryptographic Verification of Every Gate!)
# ---------------------------------------------------------------------------

def op_validate_assets(
    *,
    work_dir: str | Path,
    generator_freeze_json: str | Path | None = None,
    require_production_128: bool = True,
) -> dict[str, Any]:
    """Cryptographically validate protocol SHA, isolation, cohort/chain on-disk SHAs, and generator freeze."""
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    blockers: list[str] = []

    binding = load_frozen_protocol()
    if binding.decision_sha256 != FROZEN_DECISION_SHA256:
        blockers.append("FROZEN_PROTOCOL_SHA_MISMATCH")

    iso_sha = None
    try:
        iso_rec = verify_sealed_receipt(wd, "receipt_isolation_audit.json", expected_status=STATUS_ISOLATION_VERIFIED, gate_label="ISOLATION")
        iso_sha = iso_rec["audit_sha256"]
        fp = Path(iso_rec["full_artifact_path"])
        if not fp.exists() or sha256_file(fp) != iso_rec["full_artifact_sha256"]:
            blockers.append("ISOLATION_ARTIFACT_SHA_MISMATCH")
    except GateBlockedError as exc:
        blockers.append(str(exc))

    cohort_sha = None
    chain_sha = None
    try:
        cc_rec = verify_sealed_receipt(wd, "receipt_cohort_chain.json", expected_status="COHORT_CHAIN_FROZEN", gate_label="COHORT_CHAIN")
        cohort_sha = cc_rec["cohort_sha256"]
        chain_sha = cc_rec["chain_sha256"]
        if iso_sha is not None and cc_rec.get("isolation_audit_sha256") != iso_sha:
            blockers.append("COHORT_CHAIN_ISOLATION_SHA_MISMATCH")
        if not cc_rec.get("nesting_verified") or not cc_rec.get("relative_order_verified"):
            blockers.append("COHORT_CHAIN_NESTING_FAILED")
        cp = Path(cc_rec["cohort_file_path"])
        chp = Path(cc_rec["chain_file_path"])
        if not cp.exists() or sha256_file(cp) != cc_rec["cohort_file_sha256"]:
            blockers.append("COHORT_FILE_SHA_MISMATCH")
        if not chp.exists() or sha256_file(chp) != cc_rec["chain_file_sha256"]:
            blockers.append("CHAIN_FILE_SHA_MISMATCH")
        if require_production_128 and int(cc_rec.get("n_pilot_sources", -1)) != N_PILOT_SOURCES:
            blockers.append(
                f"PRODUCTION_DENOMINATOR_MISMATCH: n_pilot_sources={cc_rec.get('n_pilot_sources')} != {N_PILOT_SOURCES}"
            )
    except GateBlockedError as exc:
        blockers.append(str(exc))

    gf_path = Path(generator_freeze_json) if generator_freeze_json else default_generator_freeze_candidate_path()
    gen_cfg_sha = None
    try:
        _, gen_cfg_sha = load_verified_generator_config(gf_path)
    except (GateBlockedError, RuntimeError) as exc:
        blockers.append(str(exc))

    status = "PASS" if not blockers else "BLOCKED"
    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_validate_assets_receipt_v2",
            "generated_at_utc": utc_now_iso(),
            "status": status,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": binding.decision_sha256,
            "isolation_audit_sha256": iso_sha,
            "cohort_sha256": cohort_sha,
            "chain_sha256": chain_sha,
            "generator_freeze_path": str(gf_path),
            "generator_config_sha256": gen_cfg_sha,
            "require_production_128": bool(require_production_128),
            "blockers": blockers,
            "gpu_used": False,
            "v3_touched": False,
        }
    )
    atomic_write_json(_receipt_path(wd, "receipt_validate_assets.json"), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Entry 5 & 6 Gate Helpers + Local Test Backend Assembly
# ---------------------------------------------------------------------------

def check_gpu_acceptance_gate(*, work_dir: str | Path, authorized: bool) -> dict[str, Any]:
    """Cryptographically enforce all CPU prerequisites + explicit authorization before GPU acceptance."""
    if not authorized:
        raise GateBlockedError(
            "GATE_BLOCKED (GPU_ACCEPTANCE): explicit --authorize-gpu-acceptance flag required."
        )
    wd = Path(work_dir)
    iso = verify_sealed_receipt(wd, "receipt_isolation_audit.json", expected_status=STATUS_ISOLATION_VERIFIED, gate_label="ISOLATION")
    cc = verify_sealed_receipt(wd, "receipt_cohort_chain.json", expected_status="COHORT_CHAIN_FROZEN", gate_label="COHORT_CHAIN")
    val = verify_sealed_receipt(wd, "receipt_validate_assets.json", expected_status="PASS", gate_label="VALIDATE_ASSETS")
    if val["isolation_audit_sha256"] != iso["audit_sha256"] or val["cohort_sha256"] != cc["cohort_sha256"] or val["chain_sha256"] != cc["chain_sha256"]:
        raise GateBlockedError("RECEIPT_INTEGRITY_ERROR: cross-receipt SHA chain mismatch before gpu-acceptance!")
    return {"gate_open": True, "stage": "gpu-acceptance", "iso": iso, "cc": cc, "val": val}


def check_frozen_pilot_gate(
    *,
    work_dir: str | Path,
    authorized: bool,
    allow_local_test_acceptance: bool = False,
) -> dict[str, Any]:
    """Cryptographically enforce ALL 4 prior receipts + authorization + matching asset SHAs before pilot."""
    if not authorized:
        raise GateBlockedError(
            "GATE_BLOCKED (RUN_FROZEN_PILOT): explicit --authorize-frozen-pilot flag required."
        )
    wd = Path(work_dir)
    iso = verify_sealed_receipt(wd, "receipt_isolation_audit.json", expected_status=STATUS_ISOLATION_VERIFIED, gate_label="ISOLATION")
    cc = verify_sealed_receipt(wd, "receipt_cohort_chain.json", expected_status="COHORT_CHAIN_FROZEN", gate_label="COHORT_CHAIN")
    val = verify_sealed_receipt(wd, "receipt_validate_assets.json", expected_status="PASS", gate_label="VALIDATE_ASSETS")
    expected_gpu_status = None if allow_local_test_acceptance else "GPU_ACCEPTANCE_PASS"
    gpu = verify_sealed_receipt(wd, "receipt_gpu_acceptance.json", expected_status=expected_gpu_status, gate_label="GPU_ACCEPTANCE")

    if not allow_local_test_acceptance:
        if gpu.get("backend_mode") != "production_gpu":
            raise GateBlockedError(
                f"GATE_BLOCKED: refusing to run production pilot using non-production acceptance mode={gpu.get('backend_mode')!r}"
            )
        if not gpu.get("all_g1_g7_passed"):
            raise GateBlockedError("GATE_BLOCKED: G1-G7 acceptance did not pass all items!")
        if int(cc.get("n_pilot_sources", -1)) != N_PILOT_SOURCES:
            raise GateBlockedError(f"GATE_BLOCKED: production pilot requires exactly {N_PILOT_SOURCES} sources!")
    else:
        if gpu.get("status") not in {"GPU_ACCEPTANCE_PASS", "LOCAL_TEST_ACCEPTANCE_ONLY_NOT_SERVER_GPU"}:
            raise GateBlockedError(f"GATE_BLOCKED: unexpected gpu acceptance status {gpu.get('status')!r}")

    # Verify full cryptographic chain across ALL 4 receipts
    for field_name, ref_val in (
        ("isolation_audit_sha256", iso["audit_sha256"]),
        ("cohort_sha256", cc["cohort_sha256"]),
        ("chain_sha256", cc["chain_sha256"]),
        ("generator_config_sha256", val["generator_config_sha256"]),
    ):
        if gpu.get(field_name) != ref_val:
            raise GateBlockedError(f"RECEIPT_INTEGRITY_ERROR: gpu_acceptance {field_name} does not match current assets!")

    return {"gate_open": True, "stage": "run-frozen-pilot", "iso": iso, "cc": cc, "val": val, "gpu": gpu}


def _build_local_test_runtime_bundle(
    *,
    cohort_data: Mapping[str, Any],
    chain_data: Mapping[str, Any],
    generator_config: FrozenGeneratorConfig,
    fixture_data: Mapping[str, Any],
) -> dict[str, Any]:
    """Explicitly labeled LOCAL_TEST_ONLY runtime bundle for torch-free CLI end-to-end verification."""
    large_unique = chain_data["large_unique_texts"]
    large_texts = [str(u["text"]) for u in large_unique]
    large_tids = [str(u["text_id"]) for u in large_unique]
    small_mask = np.asarray(chain_data["small_membership_mask"], dtype=bool)

    d_tiny = int(fixture_data.get("embed_dim", 12))
    h_tiny = int(fixture_data.get("num_heads", 3))
    r_tiny = int(fixture_data.get("rank", 2))
    model = TinyNumpyXCLIPConditioner(embed_dim=d_tiny, num_heads=h_tiny, rank=r_tiny, seed=55)
    rng = np.random.Generator(np.random.PCG64(int(fixture_data.get("rng_seed", 2026))))
    E_mat = rng.standard_normal((len(large_texts), d_tiny))

    refs_map = fixture_data.get("references_by_vid", {})

    def _make_src_rows(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for idx, e in enumerate(entries):
            vid = str(e["representative_video_id"])
            out.append(
                {
                    "canonical_source_key": str(e["canonical_component_key"]),
                    "video_id": vid,
                    "frame_features_sha256": sha256_text(f"local_test_frame_{vid}"),
                    "I": rng.standard_normal((8, d_tiny)),
                    "q": rng.standard_normal(d_tiny),
                    "references": list(refs_map.get(vid, [f"reference {idx} alpha", f"reference {idx} beta"])),
                }
            )
        return out

    pilot_sources = _make_src_rows(cohort_data["pilot_sources"])
    calib_sources = _make_src_rows(cohort_data["calibration_sources"])
    rem_sources = _make_src_rows(cohort_data.get("remaining_train_sources", []))

    class _LocalTestRetrievalBackend:
        def __init__(self) -> None:
            self.release_calls = 0
            self.score_calls = 0

        def score_and_z(self, src: Mapping[str, Any], q_override: np.ndarray | None = None) -> tuple:
            self.score_calls += 1
            q_use = src["q"] if q_override is None else q_override
            sc, z = model.forward_direct(E_mat, src["I"], q_use)
            return sc, z, q_use / np.linalg.norm(q_use), 0.01, 1.5

        def vjp_s(self, src: Mapping[str, Any], w_s: np.ndarray) -> np.ndarray:
            gU, gV = model.vjp_direct(E_mat, src["I"], src["q"], w_s)
            return standardize_factor_gradient(gU, gV)

        def release(self) -> None:
            self.release_calls += 1

    class _LocalTestGenerationBackend:
        def __init__(self) -> None:
            self.release_calls = 0
            self.generate_calls = 0

        def generate(self, vid: str, dual: DualIdentityPromptRecord) -> tuple[str, float, float, float]:
            self.generate_calls += 1
            tok0 = dual.effective_text_ids[0][:6] if dual.effective_text_ids else "empty"
            return f"local_test_caption {vid} {tok0}", 0.02, 0.03, 4.0

        def release(self) -> None:
            self.release_calls += 1

    def _local_scorer(vid: str, pred: str, refs: Sequence[str]) -> float:
        return 50.0 + float(sum(ord(c) for c in pred) % 25)

    q_mean = np.mean([s["q"] / np.linalg.norm(s["q"]) for s in (rem_sources or calib_sources)], axis=0)
    tok = ExactNewlineAwareLocalTokenizer()
    return {
        "backend_mode": "local_test",
        "pilot_sources": pilot_sources,
        "calib_sources": calib_sources,
        "large_texts": large_texts,
        "large_tids": large_tids,
        "small_mask": small_mask,
        "q_center_mean_unit": q_mean,
        "V_factor": model.V,
        "tokenizer": tok,
        "retrieval_backend": _LocalTestRetrievalBackend(),
        "generation_backend": _LocalTestGenerationBackend(),
        "scorer_fn": _local_scorer,
    }


def assemble_production_pilot_runtime(
    *,
    cohort_data: Mapping[str, Any],
    chain_data: Mapping[str, Any],
    generator_config: FrozenGeneratorConfig,
    server_paths_json: str | Path | None = None,
    device: str = "cuda:0",
    use_h0_c_cache: bool = False,
) -> dict[str, Any]:
    """Assemble ALL real server production backends (X-CLIP, EVCap 5-beam, official PTB CIDEr + frozen train IDF)."""
    cfg_path = Path(server_paths_json) if server_paths_json else default_server_paths_config()
    cfg = read_json(cfg_path)
    xc, ft, ev = cfg["xclip"], cfg["features"], cfg["evcap"]

    large_unique = chain_data["large_unique_texts"]
    large_texts = [str(u["text"]) for u in large_unique]
    large_tids = [str(u["text_id"]) for u in large_unique]
    rep_e_rows = [int(u["rep_e_row"]) for u in large_unique]
    small_mask = np.asarray(chain_data["small_membership_mask"], dtype=bool)

    # D07: Strict upstream training-only reference asset (NEVER reads mixed train+val+test and filters!)
    from .frozen_ptb_scorer import load_training_only_references_strict, validate_query_feature_rows_strict

    allowed_train_vids = sorted(
        {
            str(v)
            for grp in ("pilot_sources", "calibration_sources", "remaining_train_sources")
            for e in cohort_data.get(grp, [])
            for v in e.get("all_video_ids", [e["representative_video_id"]])
        }
    )
    prohibited_eval_vids = [str(v) for v in cohort_data.get("prohibited_eval_video_ids", [])]
    train_refs_path = ft.get("training_only_references_json_path", ft["references_json_path"])
    refs_all = load_training_only_references_strict(
        train_refs_path,
        allowed_train_video_ids=allowed_train_vids,
        prohibited_eval_video_ids=prohibited_eval_vids,
    )
    q_all = np.load(ft["q_train_split1683_path"], mmap_mode="r")
    I_all = np.load(ft["I_train_split1683_path"], mmap_mode="r") if Path(ft["I_train_split1683_path"]).exists() else None
    ids_lines = [ln.strip() for ln in Path(ft["ids_train_split1683_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    vid_to_row = {vid: idx for idx, vid in enumerate(ids_lines)}

    # Resolve verified per-video Q-Former [16, 32, 768] cache strictly bound to checkpoint SHA[:8]
    # Primary: .../caches/frame_qformer_cache/<video_id>_<ckpt8>.npy
    # Secondary: .../caches/frame_qformer_16x32x768/<video_id>.npy (shape/finite/non-zero verified)
    qformer_ckpt_dir = Path(
        ft.get(
            "qformer_cache_ckpt_dir",
            str(Path(ft["q_train_split1683_path"]).parent.parent / "caches" / "frame_qformer_cache"),
        )
    )
    qformer_fallback_dir = Path(
        ft.get(
            "qformer_cache_16x32x768_dir",
            str(Path(ft["q_train_split1683_path"]).parent.parent / "caches" / "frame_qformer_16x32x768"),
        )
    )
    qformer_map: dict[str, Path] = {}
    qformer_meta_map: dict[str, dict[str, Any]] = {}
    for group_key in ("pilot_sources", "calibration_sources"):
        for item in cohort_data.get(group_key, []):
            vid = str(item["representative_video_id"])
            resolved = resolve_verified_qformer_cache_path(
                vid,
                checkpoint_sha256=generator_config.checkpoint_sha256,
                primary_ckpt_dir=qformer_ckpt_dir,
                fallback_16x32x768_dir=qformer_fallback_dir,
                verify_array_shape=True,
            )
            qformer_map[vid] = Path(resolved["path"])
            qformer_meta_map[vid] = resolved

    def _hydrate_sources(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for e in entries:
            vid = str(e["representative_video_id"])
            meta = qformer_meta_map[vid]
            out.append(
                {
                    "canonical_source_key": str(e["canonical_component_key"]),
                    "video_id": vid,
                    "frame_features_sha256": str(meta["sha256"]),
                    "qformer_cache_source_kind": str(meta["source_kind"]),
                    "qformer_cache_path": str(meta["path"]),
                    "references": list(refs_all[vid]),
                }
            )
        return out

    pilot_sources = _hydrate_sources(cohort_data["pilot_sources"])
    calib_sources = _hydrate_sources(cohort_data["calibration_sources"])

    # D07: Explicit missing-row & non-zero validation for pilot, calibration & remaining train q/I rows
    # (NEVER silently fall back to np.zeros(512)!)
    pilot_and_calib_vids = [str(e["representative_video_id"]) for e in list(cohort_data["pilot_sources"]) + list(cohort_data["calibration_sources"])]
    validate_query_feature_rows_strict(
        required_video_ids=pilot_and_calib_vids,
        vid_to_row=vid_to_row,
        q_matrix=q_all,
        I_matrix=I_all,
        label="pilot_and_calibration_sources",
    )
    rem_vids = [str(e["representative_video_id"]) for e in cohort_data.get("remaining_train_sources", [])]
    rem_val = validate_query_feature_rows_strict(
        required_video_ids=rem_vids,
        vid_to_row=vid_to_row,
        q_matrix=q_all,
        I_matrix=I_all,
        label="remaining_train_sources",
    )
    q_center_mean_unit = np.asarray(rem_val["q_center_mean_unit"], dtype=np.float64)

    # Frozen training IDF strictly from remaining training sources (excluding pilot & eval)
    idf_vids = [str(v) for e in cohort_data.get("remaining_train_sources", []) for v in e.get("all_video_ids", [e["representative_video_id"]])]

    ret_backend = RealServerXCLIPRetrievalBackend(
        xclip_repo_dir=xc["repo_dir"],
        xclip_checkpoint_path=xc["checkpoint_path"],
        expected_checkpoint_sha256=xc["checkpoint_sha256"],
        q_matrix_path=ft["q_train_split1683_path"],
        I_matrix_path=ft["I_train_split1683_path"],
        query_ids_path=ft["ids_train_split1683_path"],
        E_matrix_path=ft["E_videoufo_path"],
        dedup_rep_e_rows=rep_e_rows,
        device=device,
        use_h0_c_cache=use_h0_c_cache,
    )
    gen_backend = RealServerEVCapGenerationBackend(
        evcap_repo_root=ev["repo_root"],
        evcap_checkpoint_path=ev["checkpoint_path"],
        vicuna_dir=ev["vicuna_dir"],
        generator_config=generator_config,
        qformer_feature_paths_by_vid=qformer_map,
        device=device,
    )
    tok = gen_backend.load_real_vicuna_tokenizer()
    scorer = RealServerPTBCIDErScorer(
        cocoeval_dir=ev["scorer_dir"],
        references_by_vid=refs_all,
        idf_corpus_video_ids=idf_vids,
    )
    _, V_factor = init_frozen_low_rank_factors(512, LOW_RANK_R, seed=SEED_FACTOR_INIT)

    return {
        "backend_mode": "production_gpu",
        "pilot_sources": pilot_sources,
        "calib_sources": calib_sources,
        "large_texts": large_texts,
        "large_tids": large_tids,
        "small_mask": small_mask,
        "q_center_mean_unit": q_center_mean_unit,
        "V_factor": V_factor,
        "tokenizer": tok,
        "retrieval_backend": ret_backend,
        "generation_backend": gen_backend,
        "scorer_fn": scorer,
    }


# ---------------------------------------------------------------------------
# Entry 5: gpu-acceptance (Real G1-G7 Execution!)
# ---------------------------------------------------------------------------

def op_gpu_acceptance(
    *,
    work_dir: str | Path,
    authorized: bool,
    server_paths_json: str | Path | None = None,
    gpu_lock_path: str | Path = DEFAULT_SHARED_GPU_LOCK_PATH,
    local_test_fixture_json: str | Path | None = None,
) -> dict[str, Any]:
    """Execute real G1-G7 GPU acceptance under continuous budget ledger & shared GPU lock."""
    wd = Path(work_dir)
    gate = check_gpu_acceptance_gate(work_dir=wd, authorized=authorized)
    cc, val = gate["cc"], gate["val"]
    cohort_data = read_json(cc["cohort_file_path"])
    chain_data = read_json(cc["chain_file_path"])
    gen_cfg, gen_cfg_sha = load_verified_generator_config(val["generator_freeze_path"])

    ledger = ContinuousBudgetLedger(_receipt_path(wd, "pilot_budget_ledger.json"))
    lock_ctx = (
        contextlib.nullcontext()
        if local_test_fixture_json is not None
        else SharedGPULockGuard(gpu_lock_path, authorized=authorized)
    )
    with lock_ctx:
        if local_test_fixture_json is not None:
            rt = _build_local_test_runtime_bundle(
                cohort_data=cohort_data,
                chain_data=chain_data,
                generator_config=gen_cfg,
                fixture_data=read_json(local_test_fixture_json),
            )
        else:
            rt = assemble_production_pilot_runtime(
                cohort_data=cohort_data,
                chain_data=chain_data,
                generator_config=gen_cfg,
                server_paths_json=server_paths_json,
            )

        return run_gpu_acceptance_suite(
            work_dir=wd,
            backend_mode=rt["backend_mode"],
            retrieval_backend=rt["retrieval_backend"],
            generation_backend=rt["generation_backend"],
            tokenizer=rt["tokenizer"],
            generator_config=gen_cfg,
            sample_sources=rt["pilot_sources"][: min(8, len(rt["pilot_sources"]))],
            large_texts=rt["large_texts"],
            large_text_ids=rt["large_tids"],
            budget_ledger=ledger,
            cohort_sha256=cc["cohort_sha256"],
            chain_sha256=cc["chain_sha256"],
            isolation_audit_sha256=gate["iso"]["audit_sha256"],
            generator_config_sha256=gen_cfg_sha,
        )


# ---------------------------------------------------------------------------
# Entry 6: run-frozen-pilot (Real Calibration + Full Frozen Pilot Execution!)
# ---------------------------------------------------------------------------

def op_run_frozen_pilot(
    *,
    work_dir: str | Path,
    authorized: bool,
    server_paths_json: str | Path | None = None,
    gpu_lock_path: str | Path = DEFAULT_SHARED_GPU_LOCK_PATH,
    local_test_fixture_json: str | Path | None = None,
    first8_gate_count: int = 8,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Execute complete frozen pilot under cryptographic gate chain, shared GPU lock, and continuous budget ledger."""
    wd = Path(work_dir)
    is_local_test = local_test_fixture_json is not None
    gate = check_frozen_pilot_gate(
        work_dir=wd,
        authorized=authorized,
        allow_local_test_acceptance=is_local_test,
    )
    cc, val = gate["cc"], gate["val"]
    cohort_data = read_json(cc["cohort_file_path"])
    chain_data = read_json(cc["chain_file_path"])
    gen_cfg, _ = load_verified_generator_config(val["generator_freeze_path"])

    ledger = ContinuousBudgetLedger(_receipt_path(wd, "pilot_budget_ledger.json"))
    ledger.record_stage_event("run_frozen_pilot_start", {"local_test": is_local_test})

    lock_ctx = contextlib.nullcontext() if is_local_test else SharedGPULockGuard(gpu_lock_path, authorized=authorized)
    with lock_ctx:
        if is_local_test:
            fx = read_json(local_test_fixture_json)
            rt = _build_local_test_runtime_bundle(
                cohort_data=cohort_data,
                chain_data=chain_data,
                generator_config=gen_cfg,
                fixture_data=fx,
            )
            n_boot = int(fx.get("n_bootstrap", 200))
            min_comp = int(fx.get("min_comparable_sources", 2))
            min_opp = int(fx.get("min_opportunity_sources", 2))
            strict_128 = False
        else:
            rt = assemble_production_pilot_runtime(
                cohort_data=cohort_data,
                chain_data=chain_data,
                generator_config=gen_cfg,
                server_paths_json=server_paths_json,
            )
            n_boot = 10000
            min_comp = 32
            min_opp = 32
            strict_128 = True

        # Reward-free calibration on the 8 calibration sources (timed inside continuous budget ledger!)
        calib_scores: dict[str, np.ndarray] = {}
        calib_top5_caps: dict[str, list[str]] = {}
        for csrc in rt["calib_sources"]:
            sc, _, _, _, pk = rt["retrieval_backend"].score_and_z(csrc)
            ledger.update_peak_gib(pk)
            skey = str(csrc["canonical_source_key"])
            calib_scores[skey] = sc
            top5_idx = np.argsort(-sc)[:SLATE_K]
            calib_top5_caps[skey] = [rt["large_texts"][int(i)] for i in top5_idx]

        tau_cal = calibrate_tau_no_reward(calib_scores, rt["large_tids"])
        b_cal = calibrate_budget_B_no_reward(
            calib_top5_caps,
            rt["tokenizer"],
            prompt_template=gen_cfg.prompt_template,
            context_window_tokens=gen_cfg.context_window_tokens,
            decode_reserve_tokens=gen_cfg.decode_reserve_tokens,
        )
        calib_receipt = _seal_receipt(
            {
                "schema_version": "uarcap_v42_calibration_receipt_v1",
                "generated_at_utc": utc_now_iso(),
                "status": "CALIBRATION_FROZEN",
                "code_version": CODE_VERSION_TAG,
                "work_dir": str(wd.resolve()),
                "frozen_protocol_sha256": FROZEN_DECISION_SHA256,
                "tau_calibration": tau_cal,
                "budget_calibration": b_cal,
            }
        )
        atomic_write_json(_receipt_path(wd, "receipt_calibration.json"), calib_receipt)
        ledger.record_stage_event("calibration_frozen", {"tau": tau_cal["selected_tau"], "budget_B": b_cal["budget_B"]})

        guard = PilotResourceGuard(
            max_sources=len(rt["pilot_sources"]),
            max_logical_generations=MAX_LOGICAL_GENERATIONS,
            max_physical_attempts=MAX_PHYSICAL_GENERATION_ATTEMPTS,
            max_elapsed_seconds=float(MAX_ELAPSED_SECONDS),
            max_allocated_gib=float(MAX_ALLOCATED_GIB),
            budget_ledger=ledger,
        )

        report = run_frozen_pilot_execution(
            sources=rt["pilot_sources"],
            large_corpus_texts=rt["large_texts"],
            large_corpus_text_ids=rt["large_tids"],
            small_membership_mask=rt["small_mask"],
            tau=float(tau_cal["selected_tau"]),
            budget_B=int(b_cal["budget_B"]),
            q_center_mean_unit=rt["q_center_mean_unit"],
            V_factor=rt["V_factor"],
            generator_config=gen_cfg,
            tokenizer=rt["tokenizer"],
            retrieval_backend=rt["retrieval_backend"],
            generation_backend=rt["generation_backend"],
            scorer_fn=rt["scorer_fn"],
            cache_dir=wd / "v42_gen_cache",
            output_dir=wd / "pilot_out",
            resource_guard=guard,
            n_bootstrap=n_boot,
            min_comparable_sources=min_comp,
            min_opportunity_sources=min_opp,
            first8_gate_count=first8_gate_count,
            batch_size=batch_size,
            strict_production_128=strict_128,
            execution_mode=rt["backend_mode"],
        )

    run_receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_run_frozen_pilot_receipt_v1",
            "generated_at_utc": utc_now_iso(),
            "status": report["verdict"],
            "execution_mode": rt["backend_mode"],
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": FROZEN_DECISION_SHA256,
            "tau": report["tau"],
            "budget_B": report["budget_B"],
            "n_source_records": report["n_source_records"],
            "reasons": report["reasons"],
            "resource_accounting": report["resource_accounting"],
        }
    )
    atomic_write_json(_receipt_path(wd, "receipt_run_frozen_pilot.json"), run_receipt)
    ledger.record_stage_event("run_frozen_pilot_done", {"verdict": report["verdict"]})
    return report


# ---------------------------------------------------------------------------
# Entry 7: collect-results (Complete Audit Trail + Per-Source & Resource Ledgers!)
# ---------------------------------------------------------------------------

def op_collect_results(
    *,
    work_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Collect ALL receipts, cohort/chain summaries, per-source ledger, resource ledger, decision, and SHA256SUMS."""
    wd = Path(work_dir)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []
    sha_lines: list[str] = []

    candidates = [
        wd / "receipts" / "receipt_verify_release.json",
        wd / "receipts" / "receipt_inspect_assets.json",
        wd / "receipts" / "receipt_isolation_plan.json",
        wd / "receipts" / "receipt_benchmark_fingerprints.json",
        wd / "receipts" / "receipt_benchmark_workers.json",
        wd / "receipts" / "receipt_extract_fingerprints.json",
        wd / "receipts" / "receipt_validate_fingerprints.json",
        wd / "receipts" / "receipt_pdq_isolation.json",
        wd / "receipts" / "receipt_isolation_audit.json",
        wd / "receipts" / "receipt_cohort_chain.json",
        wd / "receipts" / "receipt_validate_assets.json",
        wd / "receipts" / "receipt_gpu_acceptance.json",
        wd / "receipts" / "receipt_calibration.json",
        wd / "receipts" / "receipt_run_frozen_pilot.json",
        wd / "receipts" / "pilot_budget_ledger.json",
        wd / "pdq_campaign" / "cpu_budget_benchmark_ledger.json",
        wd / "pdq_campaign" / "cpu_budget_extract_ledger.json",
        wd / "pdq_campaign" / "cpu_budget_closure_ledger.json",
        wd / "worker_sweep" / "WORKER_SCALING_REPORT.json",
        wd / "worker_sweep" / "cpu_budget_worker_sweep_ledger.json",
        wd / "artifacts" / "frozen_cohort_128_plus_8.json",
        wd / "artifacts" / "nested_chain_summary.json",
        wd / "pilot_out" / "PILOT_DECISION_SUMMARY.json",
        wd / "pilot_out" / "PILOT_PER_SOURCE_LEDGER.json",
        wd / "pilot_out" / "PILOT_RESOURCE_LEDGER.json",
    ]
    for src in candidates:
        if src.exists() and src.is_file():
            dst = od / src.name
            data = src.read_bytes()
            dst.write_bytes(data)
            h = sha256_file(dst)
            collected.append({"file": src.name, "sha256": h, "size_bytes": len(data)})
            sha_lines.append(f"{h}  {src.name}")

    manifest = {
        "schema_version": "uarcap_v42_collected_results_v2",
        "generated_at_utc": utc_now_iso(),
        "work_dir": str(wd.resolve()),
        "delivery_dir": str(od.resolve()),
        "collected_files": collected,
        "manifest_sha256": sha256_json(collected),
    }
    atomic_write_json(od / "COLLECTION_MANIFEST.json", manifest)
    mh = sha256_file(od / "COLLECTION_MANIFEST.json")
    sha_lines.append(f"{mh}  COLLECTION_MANIFEST.json")
    (od / "SHA256SUMS.txt").write_bytes(("\n".join(sorted(sha_lines)) + "\n").encode("utf-8"))
    return manifest


def _fingerprint_campaign_status(res: Mapping[str, Any]) -> str:
    """Fail-closed campaign status: never mark COMPLETE when no valid fingerprint succeeded.

    Fixes the server-observed defect where all decode failures (n_ok == 0, all UNCHECKED)
    still returned status=COMPLETE / production_eligible=true / CLI exit 0.
    """
    if res.get("complete"):
        total_done = int(res.get("n_processed_new", 0) or 0) + int(res.get("n_resumed_cached", 0) or 0)
        if total_done > 0 and int(res.get("n_ok", 0) or 0) <= 0:
            return "FAILED_NO_VALID_FINGERPRINTS"
        return "COMPLETE"
    return "PAUSED_BY_WATCHER_OR_BUDGET" if res.get("stopped_reason") else "INCOMPLETE"


def _normalize_media_manifest_records(manifest_raw: Any, *, compact: bool = False) -> list[dict[str, Any]]:
    """Accept either list[dict] or {'clips': [...]} and normalize common field aliases.

    When `compact=True`, retains only fingerprinting/isolation fields to minimize coordinator RSS
    on 1.1M-clip manifests (avoids holding redundant metadata dicts in memory).
    """
    from .media_pdq_fingerprint import canonicalize_media_source_identity

    raw_list = manifest_raw["clips"] if isinstance(manifest_raw, dict) and "clips" in manifest_raw else list(manifest_raw)
    out: list[dict[str, Any]] = []
    for r in raw_list:
        cid = str(r.get("clip_id") or r.get("video_id") or r.get("id") or "")
        fpath = str(r.get("file_path") or r.get("path") or r.get("video_path") or "")
        raw_src = r.get("raw_source_key") or r.get("source_key") or r.get("canonical_source_key") or r.get("url")
        csrc = r.get("canonical_source_key")
        if not csrc and raw_src:
            csrc = canonicalize_media_source_identity(str(raw_src))["canonical_source_key"]
        roles = r.get("roles")
        if not roles:
            single_role = r.get("role") or r.get("split")
            roles = [str(single_role)] if single_role else ["donor"]
        dur = r.get("duration_sec")
        if dur is None:
            dur = r.get("duration")
        norm = {
            "clip_id": cid,
            "file_path": fpath,
            "raw_source_key": raw_src,
            "canonical_source_key": csrc,
            "roles": list(roles),
            "duration_sec": float(dur) if dur is not None else None,
            "is_protected_anchor": bool(r.get("is_protected_anchor", False)),
        }
        if not compact:
            out.append({**dict(r), **norm})
        else:
            out.append(norm)
    return out


def _load_media_manifest_compact(media_manifest_json: str | Path) -> list[dict[str, Any]]:
    raw = read_json(media_manifest_json)
    recs = _normalize_media_manifest_records(raw, compact=True)
    del raw
    gc.collect()
    return recs


def _resolve_workers_option(work_dir: Path, workers: int, auto_workers_from_receipt: bool) -> int:
    from .mp_runtime import validate_workers

    if auto_workers_from_receipt:
        rec = verify_sealed_receipt(
            work_dir,
            "receipt_benchmark_workers.json",
            expected_status="OPTIMAL_SAFE_SELECTED",
            gate_label="WORKER_SCALING",
        )
        chosen = rec.get("recommended_workers")
        if chosen is None:
            raise GateBlockedError("WORKER_SCALING_NO_RECOMMENDATION: receipt_benchmark_workers.json has null recommended_workers.")
        return validate_workers(int(chosen))
    return validate_workers(workers)


def _protocol_work_paths(work_dir: Path, isolation_protocol: str) -> dict[str, Any]:
    """Return segregated storage paths so `v1_pdq256`, `v2_pdqx`, and `v2_1_pdqx` NEVER mix caches or overwrite prior evidence."""
    from .media_pdq_fingerprint import (
        ISOLATION_PROTOCOL_V2,
        ISOLATION_PROTOCOL_V2_1,
        validate_isolation_protocol,
    )

    proto = validate_isolation_protocol(isolation_protocol)
    if proto == ISOLATION_PROTOCOL_V2_1:
        return {
            "isolation_protocol": proto,
            "val_dir": work_dir / "pdq_validation_v2_1_pdqx",
            "campaign_dir": work_dir / "pdq_campaign_v2_1_pdqx",
            "sweep_dir": work_dir / "worker_sweep_v2_1_pdqx",
            "closure_db": work_dir / "pdq_isolation_store_v2_1_pdqx.sqlite",
            "val_receipt_name": "receipt_validate_fingerprints_v2_1_pdqx.json",
            "v1_val_ledger": work_dir / "pdq_validation" / "cpu_budget_s3a_ledger.json",
            "v2_val_ledger": work_dir / "pdq_validation_v2_pdqx" / "cpu_budget_s3a_ledger.json",
            "v1_benchmark_ledger": work_dir / "pdq_campaign" / "cpu_budget_benchmark_ledger.json",
            "v2_benchmark_ledger": work_dir / "pdq_campaign_v2_pdqx" / "cpu_budget_benchmark_ledger.json",
        }
    if proto == ISOLATION_PROTOCOL_V2:
        return {
            "isolation_protocol": proto,
            "val_dir": work_dir / "pdq_validation_v2_pdqx",
            "campaign_dir": work_dir / "pdq_campaign_v2_pdqx",
            "sweep_dir": work_dir / "worker_sweep_v2_pdqx",
            "closure_db": work_dir / "pdq_isolation_store_v2_pdqx.sqlite",
            "val_receipt_name": "receipt_validate_fingerprints_v2_pdqx.json",
            "v1_val_ledger": work_dir / "pdq_validation" / "cpu_budget_s3a_ledger.json",
            "v2_val_ledger": work_dir / "pdq_validation_v2_pdqx" / "cpu_budget_s3a_ledger.json",
            "v1_benchmark_ledger": work_dir / "pdq_campaign" / "cpu_budget_benchmark_ledger.json",
            "v2_benchmark_ledger": work_dir / "pdq_campaign_v2_pdqx" / "cpu_budget_benchmark_ledger.json",
        }
    return {
        "isolation_protocol": proto,
        "val_dir": work_dir / "pdq_validation",
        "campaign_dir": work_dir / "pdq_campaign",
        "sweep_dir": work_dir / "worker_sweep",
        "closure_db": work_dir / "pdq_isolation_store.sqlite",
        "val_receipt_name": "receipt_validate_fingerprints.json",
        "v1_val_ledger": work_dir / "pdq_validation" / "cpu_budget_s3a_ledger.json",
        "v2_val_ledger": work_dir / "pdq_validation_v2_pdqx" / "cpu_budget_s3a_ledger.json",
        "v1_benchmark_ledger": work_dir / "pdq_campaign" / "cpu_budget_benchmark_ledger.json",
        "v2_benchmark_ledger": work_dir / "pdq_campaign_v2_pdqx" / "cpu_budget_benchmark_ledger.json",
    }


def _archive_prior_v1_receipt_if_needed(work_dir: Path, filename: str, archive_name: str) -> None:
    """Preserve an existing v1 receipt untouched under `archive_name` before updating the latest pointer."""
    cur = _receipt_path(work_dir, filename)
    arch = _receipt_path(work_dir, archive_name)
    if cur.exists() and not arch.exists():
        try:
            obj = read_json(cur)
            if str(obj.get("isolation_protocol", "v1_pdq256")) == "v1_pdq256":
                shutil.copy2(cur, arch)
        except Exception:
            pass


def _archive_prior_protocol_receipt_if_needed(
    work_dir: Path,
    filename: str,
    prior_protocol: str,
    archive_name: str,
) -> None:
    """Preserve an existing receipt matching `prior_protocol` untouched under `archive_name`."""
    cur = _receipt_path(work_dir, filename)
    arch = _receipt_path(work_dir, archive_name)
    if cur.exists() and not arch.exists():
        try:
            obj = read_json(cur)
            if str(obj.get("isolation_protocol", "v1_pdq256")) == str(prior_protocol):
                shutil.copy2(cur, arch)
        except Exception:
            pass


def _verify_protocol_and_goldens(proto: str, pdq_backend_mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    from .media_pdq_fingerprint import (
        ISOLATION_PROTOCOL_V2,
        ISOLATION_PROTOCOL_V2_1,
        verify_pdq_backend_against_goldens,
        verify_pdqx_backend_against_goldens,
        verify_pdqx_v21_backend_against_goldens,
    )
    from .protocol import verify_frozen_protocols_raw_bytes

    proto_ok = verify_frozen_protocols_raw_bytes(
        require_v2=(proto in (ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1)),
        require_v2_1=(proto == ISOLATION_PROTOCOL_V2_1),
    )
    if proto == ISOLATION_PROTOCOL_V2_1:
        goldens_ok = verify_pdqx_v21_backend_against_goldens()
    elif proto == ISOLATION_PROTOCOL_V2:
        goldens_ok = verify_pdqx_backend_against_goldens()
    else:
        goldens_ok = verify_pdq_backend_against_goldens(backend_mode=pdq_backend_mode)
    return proto_ok, goldens_ok


# ---------------------------------------------------------------------------
# Entry 0 (D01): verify-release (Raw-Byte Protocol + SHA256SUMS + PDQ/PDQ-X Goldens)
# ---------------------------------------------------------------------------

def op_verify_release(
    *,
    package_root: str | Path | None = None,
    work_dir: str | Path | None = None,
    verify_pdq_goldens: bool = True,
    pdq_backend_mode: str = "numpy_locked",
    cross_check_native_pdq: bool = False,
) -> dict[str, Any]:
    """Verify release manifest raw bytes, frozen protocols (v1 + v2 + v2_1), and locked PDQ/PDQ-X goldens."""
    from .media_pdq_fingerprint import (
        verify_pdq_backend_against_goldens,
        verify_pdqx_backend_against_goldens,
        verify_pdqx_v21_backend_against_goldens,
    )
    from .protocol import verify_release_manifest

    manifest = verify_release_manifest(package_root)
    pdq_check = (
        verify_pdq_backend_against_goldens(
            backend_mode=pdq_backend_mode,
            cross_check_native_if_available=cross_check_native_pdq,
        )
        if verify_pdq_goldens
        else None
    )
    pdqx_check = verify_pdqx_backend_against_goldens() if verify_pdq_goldens else None
    pdqx_v21_check = verify_pdqx_v21_backend_against_goldens() if verify_pdq_goldens else None
    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_release_verification_receipt_v1",
            "generated_at_utc": utc_now_iso(),
            "status": "RELEASE_VERIFIED",
            "execution_scope": "production",
            "production_eligible": True,
            "code_version": CODE_VERSION_TAG,
            "release_manifest": manifest,
            "pdq_goldens_verification": pdq_check,
            "pdqx_v2_goldens_verification": pdqx_check,
            "pdqx_v21_goldens_verification": pdqx_v21_check,
        }
    )
    if work_dir is not None:
        wd = Path(work_dir)
        wd.mkdir(parents=True, exist_ok=True)
        atomic_write_json(_receipt_path(wd, "receipt_verify_release.json"), receipt)
    return receipt


def _verify_validation_gate_receipt(
    work_dir: Path,
    manifest_sha: str,
    *,
    require_full_protocol_scale: bool,
    expected_toolchain_digest: str | None = None,
    expected_isolation_protocol: str = "v1_pdq256",
) -> dict[str, Any]:
    """Cryptographically verify sealed validation receipt + underlying `PDQ_VALIDATION_REPORT.json`."""
    from .media_pdq_fingerprint import (
        ISOLATION_PROTOCOL_V1,
        ISOLATION_PROTOCOL_V2,
        ISOLATION_PROTOCOL_V2_1,
        validate_isolation_protocol,
    )
    from .media_validation_suite import verify_validation_report_strict

    exp_proto = validate_isolation_protocol(expected_isolation_protocol)
    if exp_proto == ISOLATION_PROTOCOL_V2_1:
        primary_name = "receipt_validate_fingerprints_v2_1_pdqx.json"
    elif exp_proto == ISOLATION_PROTOCOL_V2:
        primary_name = "receipt_validate_fingerprints_v2_pdqx.json"
    else:
        primary_name = "receipt_validate_fingerprints.json"
    val_receipt_name = primary_name if _receipt_path(work_dir, primary_name).exists() else "receipt_validate_fingerprints.json"
    val_receipt_path = _receipt_path(work_dir, val_receipt_name)
    violations: list[str] = []
    val_full_scale = False
    receipt_sha: str | None = None
    report_sha: str | None = None
    vr: dict[str, Any] | None = None

    if not val_receipt_path.exists():
        violations.append("VALIDATION_RECEIPT_MISSING")
        return {
            "verified": False,
            "full_protocol_scale": False,
            "violations": violations,
            "receipt_sha256": None,
            "report_sha256": None,
            "receipt": None,
        }

    try:
        vr = verify_sealed_receipt(work_dir, val_receipt_name, gate_label="PDQ_VALIDATION")
        receipt_sha = str(vr.get("receipt_sha256"))
    except Exception as exc:
        try:
            vr = read_json(val_receipt_path)
        except Exception:
            vr = {}
        violations.append(f"VALIDATION_RECEIPT_SEAL_INVALID:{exc}")

    rec_proto = str(vr.get("isolation_protocol", ISOLATION_PROTOCOL_V1))
    if rec_proto != exp_proto:
        violations.append(f"VALIDATION_RECEIPT_PROTOCOL_MISMATCH:{rec_proto}!={exp_proto}")

    if str(vr.get("media_manifest_sha256")) != str(manifest_sha):
        violations.append("VALIDATION_RECEIPT_MANIFEST_SHA_MISMATCH")

    if require_full_protocol_scale:
        if not bool(vr.get("full_protocol_scale")):
            violations.append("VALIDATION_RECEIPT_NOT_FULL_PROTOCOL_SCALE")
        if not bool(vr.get("production_eligible")):
            violations.append("VALIDATION_RECEIPT_NOT_PRODUCTION_ELIGIBLE")

    rep_p = Path(str(vr.get("report_path", "")))
    expected_rep_sha = str(vr.get("report_sha256", ""))
    if not expected_rep_sha or not rep_p.exists() or not rep_p.is_file() or sha256_file(rep_p) != expected_rep_sha:
        violations.append("VALIDATION_REPORT_MISSING_OR_SHA_MISMATCH")
    else:
        report_sha = expected_rep_sha
        rep_obj = read_json(rep_p)
        chk = verify_validation_report_strict(
            rep_obj,
            require_full_protocol_scale=require_full_protocol_scale,
            expected_toolchain_digest=expected_toolchain_digest,
            expected_isolation_protocol=exp_proto,
        )
        if not chk["verified"]:
            violations.extend(chk["violations"])

    if not bool(vr.get("all_gates_passed")) or vr.get("status") != "VALIDATION_PASS":
        violations.append(f"VALIDATION_RECEIPT_STATUS_NOT_PASS:{vr.get('status')}")

    val_full_scale = bool(vr.get("full_protocol_scale"))
    verified = len(violations) == 0
    return {
        "verified": verified,
        "full_protocol_scale": val_full_scale,
        "violations": violations,
        "receipt_sha256": receipt_sha,
        "report_sha256": report_sha,
        "receipt": vr,
    }


# ---------------------------------------------------------------------------
# Entry 8: benchmark-fingerprints (1024-Clip Duration-Quartile Benchmark, Reusable Shards)
# ---------------------------------------------------------------------------

def op_benchmark_fingerprints(
    *,
    work_dir: str | Path,
    media_manifest_json: str | Path,
    per_quartile: int = 256,
    shard_size: int = 256,
    workers: int = 1,
    max_wall_seconds: float | None = None,
    per_clip_timeout_sec: float = 120.0,
    pdq_backend_mode: str = "numpy_locked",
    isolation_protocol: str = "v1_pdq256",
    server_paths_json: str | Path | None = None,
    old_v3_heartbeat_path: str | Path | None = None,
    v3_whitelist_path: str | Path | None = None,
    v3_status_path: str | Path | None = None,
    v3_terminal_receipt_path: str | Path | None = None,
    v3_watchdog_path: str | Path | None = None,
    allow_active_v3_overlap: bool = False,
    disable_v3_guard_for_local_test: bool = False,
    min_free_disk_gib: float = 20.0,
) -> dict[str, Any]:
    """Execute Codex 1024-clip duration-quartile benchmark (`SHA256('iso42|'+clip_id)`), reusable shards.

    Outside the 4-hour pilot GPU clock; CPU-only, single-threaded decoding per worker (1..24 workers),
    locked PDQ/PDQ-X goldens + S0 V3 guard. Uses protocol-segregated directories so `v1_pdq256` and `v2_pdqx`
    NEVER mix caches while preserving prior ledgers untouched.
    """
    from .media_pdq_fingerprint import (
        ISOLATION_PROTOCOL_V2,
        ISOLATION_PROTOCOL_V2_1,
        OldV3HealthWatcher,
        run_sharded_fingerprint_campaign,
        select_1024_benchmark_clips,
        validate_isolation_protocol,
    )
    from .mp_runtime import validate_workers

    proto = validate_isolation_protocol(isolation_protocol)
    n_workers = validate_workers(workers)
    if max_wall_seconds is not None and (not math.isfinite(float(max_wall_seconds)) or float(max_wall_seconds) <= 0.0):
        raise GateBlockedError(f"CPU_CAMPAIGN_CAP_INVALID: --max-wall-seconds must be finite and > 0, got {max_wall_seconds!r}")

    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    proto_ok, goldens_ok = _verify_protocol_and_goldens(proto, pdq_backend_mode)

    records = _load_media_manifest_compact(media_manifest_json)
    donor_records = [r for r in records if "donor" in r.get("roles", ["donor"]) and not r.get("is_protected_anchor", False)]
    selected = select_1024_benchmark_clips(donor_records, per_quartile=per_quartile)
    del records, donor_records
    gc.collect()

    hb_path = old_v3_heartbeat_path
    if hb_path is None and not disable_v3_guard_for_local_test:
        cfg_path = Path(server_paths_json) if server_paths_json else default_server_paths_config()
        if cfg_path.exists():
            hb_path = read_json(cfg_path).get("features", {}).get("old_v3_heartbeat_path")

    watcher = OldV3HealthWatcher(
        heartbeat_path=hb_path,
        whitelist_path=v3_whitelist_path,
        status_path=v3_status_path,
        terminal_receipt_path=v3_terminal_receipt_path,
        watchdog_path=v3_watchdog_path,
        disk_check_path=wd,
        min_free_disk_gib=min_free_disk_gib,
        check_interval_sec=60.0,
        allow_active_v3_overlap=allow_active_v3_overlap,
        v3_guard_enabled=not bool(disable_v3_guard_for_local_test),
    )
    paths = _protocol_work_paths(wd, proto)
    campaign_dir = paths["campaign_dir"]
    if proto == ISOLATION_PROTOCOL_V2_1:
        prior_ledgers = [paths["v1_benchmark_ledger"], paths["v2_benchmark_ledger"]]
    elif proto == ISOLATION_PROTOCOL_V2:
        prior_ledgers = [paths["v1_benchmark_ledger"]]
    else:
        prior_ledgers = None
    res = run_sharded_fingerprint_campaign(
        items=selected,
        output_dir=campaign_dir,
        shard_size=shard_size,
        workers=n_workers,
        max_wall_seconds=max_wall_seconds,
        per_clip_timeout_sec=per_clip_timeout_sec,
        backend_mode=pdq_backend_mode,
        isolation_protocol=proto,
        watcher=watcher,
        ledger_filename="cpu_budget_benchmark_ledger.json",
        budget_phase="benchmark",
        prior_ledger_paths=prior_ledgers,
        summary_filename="CAMPAIGN_SUMMARY_BENCHMARK.json",
        total_corpus_size_for_projection=1_101_712,
    )

    wall_s = max(1e-6, float(res["wall_seconds"]))
    n_new = int(res["n_processed_new"])
    clips_per_sec = float(n_new) / wall_s if n_new > 0 else 0.0
    total_target_clips = 1_101_712
    projected_wall_hours = (float(total_target_clips) / clips_per_sec / 3600.0) if clips_per_sec > 0 else None
    status_str = _fingerprint_campaign_status(res)
    is_prod_scope = (not disable_v3_guard_for_local_test) and (per_quartile == 256)

    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_benchmark_fingerprints_receipt_v4",
            "isolation_protocol": proto,
            "generated_at_utc": utc_now_iso(),
            "status": status_str,
            "workers": n_workers,
            "per_worker_decode_threads": 1,
            "execution_scope": "production" if is_prod_scope else "fixture_test_only",
            "production_eligible": bool(is_prod_scope and status_str == "COMPLETE"),
            "outside_4h_pilot_clock": True,
            "gpu_used": False,
            "v3_touched": False,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": proto_ok["decision_sha256"],
            "isolation_addendum_sha256": proto_ok["addendum_sha256"],
            "isolation_addendum_v2_sha256": proto_ok.get("addendum_v2_sha256"),
            "isolation_addendum_v2_1_sha256": proto_ok.get("addendum_v2_1_sha256"),
            "pdq_backend_mode": pdq_backend_mode,
            "pdq_goldens_sha256": goldens_ok["goldens_sha256"],
            "media_manifest_sha256": sha256_file(media_manifest_json),
            "per_quartile_requested": int(per_quartile),
            "n_selected": len(selected),
            "shard_dir": str((campaign_dir / "shards").resolve()),
            "reusable_shards": True,
            "budget_ledger_path": res["budget_ledger_path"],
            "peak_total_rss_gib": res.get("peak_total_rss_gib"),
            "campaign_summary": res,
            "measured_clips_per_sec": clips_per_sec,
            "projected_1101712_clips_wall_hours_at_workers": projected_wall_hours,
            "projected_1101712_clips_wall_hours_single_proc": projected_wall_hours if n_workers == 1 else None,
            "authorization_note": "Benchmark measurement only; 24.4825h historical estimate is NOT authorization. Full CPU campaign requires scientific validation pass, explicit `--authorize-cpu-campaign`, and explicit `--max-wall-seconds`.",
        }
    )
    if proto == ISOLATION_PROTOCOL_V2_1:
        _archive_prior_v1_receipt_if_needed(wd, "receipt_benchmark_fingerprints.json", "receipt_benchmark_fingerprints_v1_archive.json")
        _archive_prior_protocol_receipt_if_needed(wd, "receipt_benchmark_fingerprints.json", ISOLATION_PROTOCOL_V2, "receipt_benchmark_fingerprints_v2_pdqx_archive.json")
        atomic_write_json(_receipt_path(wd, "receipt_benchmark_fingerprints_v2_1_pdqx.json"), receipt)
    elif proto == ISOLATION_PROTOCOL_V2:
        _archive_prior_v1_receipt_if_needed(wd, "receipt_benchmark_fingerprints.json", "receipt_benchmark_fingerprints_v1_archive.json")
        atomic_write_json(_receipt_path(wd, "receipt_benchmark_fingerprints_v2_pdqx.json"), receipt)
    atomic_write_json(_receipt_path(wd, "receipt_benchmark_fingerprints.json"), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Entry 8b: benchmark-workers (Multi-Process Scaling Sweep & Auto-Selector)
# ---------------------------------------------------------------------------

def op_benchmark_workers(
    *,
    work_dir: str | Path,
    media_manifest_json: str | Path,
    worker_counts: Sequence[int] = (1, 2, 4, 8, 16, 24),
    per_quartile: int = 64,
    shard_size: int = 256,
    max_wall_seconds: float | None = 3600.0,
    per_clip_timeout_sec: float = 120.0,
    max_ram_fraction: float = 0.50,
    min_free_ram_gib: float = 16.0,
    min_marginal_gain_pct: float = 3.0,
    max_iowait_pct: float = 35.0,
    efficiency_margin_pct: float = 3.0,
    keep_sweep_shards: bool = False,
    pdq_backend_mode: str = "numpy_locked",
    isolation_protocol: str = "v1_pdq256",
    server_paths_json: str | Path | None = None,
    old_v3_heartbeat_path: str | Path | None = None,
    v3_whitelist_path: str | Path | None = None,
    v3_status_path: str | Path | None = None,
    v3_terminal_receipt_path: str | Path | None = None,
    v3_watchdog_path: str | Path | None = None,
    allow_active_v3_overlap: bool = False,
    disable_v3_guard_for_local_test: bool = False,
    min_free_disk_gib: float = 20.0,
) -> dict[str, Any]:
    """Sweep worker counts `{1, 2, 4, 8, 16, 24}` on fresh stratified clips, verify bit-exact equivalence,
    measure peak aggregate RSS and disk/IO saturation, and automatically select the optimal safe worker config.
    """
    import hashlib

    from .cpu_budget import PersistentCPUBudget
    from .media_pdq_fingerprint import (
        ISOLATION_PROTOCOL_V2,
        ISOLATION_PROTOCOL_V2_1,
        OldV3HealthWatcher,
        load_fingerprint_shards,
        run_sharded_fingerprint_campaign,
        select_1024_benchmark_clips,
        validate_isolation_protocol,
    )
    from .mp_runtime import (
        get_host_resources,
        select_optimal_safe_workers,
        validate_worker_sweep_counts,
    )

    proto = validate_isolation_protocol(isolation_protocol)
    counts = validate_worker_sweep_counts(worker_counts)
    if max_wall_seconds is not None and (not math.isfinite(float(max_wall_seconds)) or float(max_wall_seconds) <= 0.0):
        raise GateBlockedError(f"CPU_CAMPAIGN_CAP_INVALID: --max-wall-seconds must be finite and > 0, got {max_wall_seconds!r}")

    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    proto_ok, goldens_ok = _verify_protocol_and_goldens(proto, pdq_backend_mode)
    manifest_sha = sha256_file(media_manifest_json)

    # Load full manifest ONCE in coordinator, select stratified clip set, then drop full manifest before spawning!
    records = _load_media_manifest_compact(media_manifest_json)
    donor_records = [r for r in records if "donor" in r.get("roles", ["donor"]) and not r.get("is_protected_anchor", False)]
    selected = select_1024_benchmark_clips(donor_records, per_quartile=per_quartile)
    del records, donor_records
    gc.collect()

    hb_path = old_v3_heartbeat_path
    if hb_path is None and not disable_v3_guard_for_local_test:
        cfg_path = Path(server_paths_json) if server_paths_json else default_server_paths_config()
        if cfg_path.exists():
            hb_path = read_json(cfg_path).get("features", {}).get("old_v3_heartbeat_path")

    watcher = OldV3HealthWatcher(
        heartbeat_path=hb_path,
        whitelist_path=v3_whitelist_path,
        status_path=v3_status_path,
        terminal_receipt_path=v3_terminal_receipt_path,
        watchdog_path=v3_watchdog_path,
        disk_check_path=wd,
        min_free_disk_gib=min_free_disk_gib,
        check_interval_sec=60.0,
        allow_active_v3_overlap=allow_active_v3_overlap,
        v3_guard_enabled=not bool(disable_v3_guard_for_local_test),
    )

    paths = _protocol_work_paths(wd, proto)
    sweep_root = paths["sweep_dir"]
    sweep_root.mkdir(parents=True, exist_ok=True)
    sweep_budget = PersistentCPUBudget(
        sweep_root / "cpu_budget_worker_sweep_ledger.json",
        max_wall_seconds=max_wall_seconds,
        phase="worker_scaling_sweep",
    )

    host_res = get_host_resources()
    host_total_ram_gib = float(host_res.get("total_ram_gib") or 0.0)
    host_cpu_count = int(host_res.get("cpu_count") or 1)

    def _compute_shard_fingerprint_digest(shard_dir: Path) -> dict[str, Any]:
        loaded = load_fingerprint_shards(shard_dir, expected_isolation_protocol=proto)
        clip_sigs = sorted(
            (
                str(c["clip_id"]),
                str(c.get("file_sha256")),
                str(c.get("decode_status")),
                str(c.get("fingerprint_status")),
                int(c.get("n_valid_frames", 0)),
                int(c.get("n_distinct_orig_hashes", 0)),
                str(c.get("fingerprint_digest")),
            )
            for c in loaded["clips"]
        )
        arr_digests = {}
        for k in ("orig_hashes", "mirror_hashes", "pts", "frame_idx", "quality", "clip_offsets"):
            arr_digests[k] = hashlib.sha256(np.ascontiguousarray(loaded[k]).tobytes()).hexdigest()
        return {
            "n_clips": len(loaded["clips"]),
            "clip_sigs_sha256": sha256_json(clip_sigs),
            "array_digests": arr_digests,
        }

    baseline_sig: dict[str, Any] | None = None
    measurements: list[dict[str, Any]] = []
    total_target_clips = 1_101_712

    for w in counts:
        run_dir = sweep_root / f"w_{w:02d}"
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
        run_dir.mkdir(parents=True, exist_ok=True)

        res = run_sharded_fingerprint_campaign(
            items=selected,
            output_dir=run_dir,
            shard_size=shard_size,
            workers=w,
            per_clip_timeout_sec=per_clip_timeout_sec,
            backend_mode=pdq_backend_mode,
            isolation_protocol=proto,
            watcher=watcher,
            cpu_budget=sweep_budget,
            summary_filename=f"CAMPAIGN_SUMMARY_W{w:02d}.json",
            total_corpus_size_for_projection=total_target_clips,
        )
        status_str = _fingerprint_campaign_status(res)
        wall_s = max(1e-6, float(res["wall_seconds"]))
        n_new = int(res["n_processed_new"])
        tps = float(n_new) / wall_s if n_new > 0 else 0.0
        proj_h = round((float(total_target_clips) / tps) / 3600.0, 3) if tps > 0.0 else None

        sig = _compute_shard_fingerprint_digest(run_dir / "shards")
        if baseline_sig is None:
            baseline_sig = sig
            bit_exact = True
            arrays_exact = True
        else:
            bit_exact = (sig["clip_sigs_sha256"] == baseline_sig["clip_sigs_sha256"]) and (sig["n_clips"] == baseline_sig["n_clips"])
            arrays_exact = sig["array_digests"] == baseline_sig["array_digests"]

        measurements.append(
            {
                "workers": int(w),
                "status": status_str,
                "complete": bool(res["complete"]),
                "stopped_reason": res.get("stopped_reason"),
                "n_selected": len(selected),
                "n_processed_new": n_new,
                "n_ok": int(res["n_ok"]),
                "n_unchecked": int(res["n_unchecked"]),
                "n_decode_errors": int(res["n_decode_errors"]),
                "all_decodes_failed": bool(res["all_decodes_failed"]),
                "n_timeouts": int(res.get("n_timeouts", 0)),
                "worker_failures": int(res.get("worker_failures", 0)),
                "wall_seconds": float(res["wall_seconds"]),
                "cpu_seconds": float(res["cpu_seconds"]),
                "measured_clips_per_sec": round(tps, 4),
                "projected_1101712_wall_hours": proj_h,
                "bytes_read": int(res["bytes_read"]),
                "disk_mb_per_sec": float(res["disk_mb_per_sec"]),
                "avg_iowait_pct": res.get("avg_iowait_pct"),
                "peak_coordinator_rss_gib": float(res.get("peak_coordinator_rss_gib", 0.0)),
                "peak_workers_rss_gib": float(res.get("peak_workers_rss_gib", 0.0)),
                "peak_total_rss_gib": float(res.get("peak_total_rss_gib", 0.0)),
                "per_clip_wall_timing": res.get("per_clip_wall_timing"),
                "bit_exact_vs_baseline": bool(bit_exact),
                "shard_arrays_exact_vs_baseline": bool(arrays_exact),
                "clip_sigs_sha256": sig["clip_sigs_sha256"],
            }
        )

        if not keep_sweep_shards:
            shutil.rmtree(run_dir / "shards", ignore_errors=True)

        sr = str(res.get("stopped_reason") or "")
        if "WATCHER" in sr or "BUDGET" in sr:
            break

    selection = select_optimal_safe_workers(
        measurements,
        host_total_ram_gib=host_total_ram_gib,
        host_cpu_count=host_cpu_count,
        max_ram_fraction=max_ram_fraction,
        min_free_ram_gib=min_free_ram_gib,
        min_marginal_gain_pct=min_marginal_gain_pct,
        max_iowait_pct=max_iowait_pct,
        efficiency_margin_pct=efficiency_margin_pct,
    )

    report = {
        "schema_version": "uarcap_v42_worker_scaling_report_v1",
        "generated_at_utc": utc_now_iso(),
        "host_resources": host_res,
        "worker_counts_requested": counts,
        "per_quartile_requested": int(per_quartile),
        "n_selected_per_config": len(selected),
        "selection_policy": {
            "max_ram_fraction": float(max_ram_fraction),
            "min_free_ram_gib": float(min_free_ram_gib),
            "min_marginal_gain_pct": float(min_marginal_gain_pct),
            "max_iowait_pct": float(max_iowait_pct),
            "efficiency_margin_pct": float(efficiency_margin_pct),
        },
        "selection": selection,
        "sweep_budget_snapshot": sweep_budget.snapshot(),
    }
    report_path = sweep_root / "WORKER_SCALING_REPORT.json"
    atomic_write_json(report_path, report)

    rec_w = selection.get("recommended_workers")
    is_prod_scope = not bool(disable_v3_guard_for_local_test)
    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_benchmark_workers_receipt_v1",
            "isolation_protocol": proto,
            "generated_at_utc": utc_now_iso(),
            "status": str(selection["selection_status"]),
            "execution_scope": "production" if is_prod_scope else "fixture_test_only",
            "production_eligible": bool(is_prod_scope and rec_w is not None),
            "outside_4h_pilot_clock": True,
            "gpu_used": False,
            "v3_touched": False,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": proto_ok["decision_sha256"],
            "isolation_addendum_sha256": proto_ok["addendum_sha256"],
            "isolation_addendum_v2_sha256": proto_ok.get("addendum_v2_sha256"),
            "isolation_addendum_v2_1_sha256": proto_ok.get("addendum_v2_1_sha256"),
            "pdq_backend_mode": pdq_backend_mode,
            "pdq_goldens_sha256": goldens_ok["goldens_sha256"],
            "media_manifest_sha256": manifest_sha,
            "host_resources": host_res,
            "recommended_workers": rec_w,
            "recommended_projected_wall_hours": selection.get("recommended_projected_wall_hours"),
            "recommended_speedup_vs_baseline": selection.get("recommended_speedup_vs_baseline"),
            "recommended_peak_total_rss_gib": selection.get("recommended_peak_total_rss_gib"),
            "selection_rationale": selection.get("selection_rationale"),
            "all_eligible_bit_exact": all(bool(m.get("bit_exact_vs_baseline")) for m in selection.get("evaluated_configs", []) if m.get("eligible_for_selection")),
            "report_path": str(report_path.resolve()),
            "report_sha256": sha256_file(report_path),
            "evaluated_configs": selection.get("evaluated_configs", []),
        }
    )
    if proto == ISOLATION_PROTOCOL_V2_1:
        _archive_prior_v1_receipt_if_needed(wd, "receipt_benchmark_workers.json", "receipt_benchmark_workers_v1_archive.json")
        _archive_prior_protocol_receipt_if_needed(wd, "receipt_benchmark_workers.json", ISOLATION_PROTOCOL_V2, "receipt_benchmark_workers_v2_pdqx_archive.json")
        atomic_write_json(_receipt_path(wd, "receipt_benchmark_workers_v2_1_pdqx.json"), receipt)
    elif proto == ISOLATION_PROTOCOL_V2:
        _archive_prior_v1_receipt_if_needed(wd, "receipt_benchmark_workers.json", "receipt_benchmark_workers_v1_archive.json")
        atomic_write_json(_receipt_path(wd, "receipt_benchmark_workers_v2_pdqx.json"), receipt)
    atomic_write_json(_receipt_path(wd, "receipt_benchmark_workers.json"), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Entry 9: extract-fingerprints (Resumable Sharded Meta PDQ256 / PDQ-X v2 Campaign)
# ---------------------------------------------------------------------------

def op_extract_fingerprints(
    *,
    work_dir: str | Path,
    media_manifest_json: str | Path,
    authorized: bool = False,
    allow_local_smoke_unauth: bool = False,
    allow_unit_test_scale: bool = False,
    require_validation_pass: bool = True,
    shard_size: int = 2000,
    workers: int = 1,
    auto_workers_from_receipt: bool = False,
    max_ram_fraction: float | None = None,
    max_wall_seconds: float | None = None,
    per_clip_timeout_sec: float = 120.0,
    max_clips: int | None = None,
    pdq_backend_mode: str = "numpy_locked",
    isolation_protocol: str = "v1_pdq256",
    server_paths_json: str | Path | None = None,
    old_v3_heartbeat_path: str | Path | None = None,
    v3_whitelist_path: str | Path | None = None,
    v3_status_path: str | Path | None = None,
    v3_terminal_receipt_path: str | Path | None = None,
    v3_watchdog_path: str | Path | None = None,
    allow_active_v3_overlap: bool = False,
    disable_v3_guard_for_local_test: bool = False,
    min_free_disk_gib: float = 20.0,
) -> dict[str, Any]:
    """Execute resumable sharded CPU perceptual fingerprinting campaign (`v1_pdq256` or `v2_pdqx`).

    Production campaign (`authorized=True`, `allow_local_smoke_unauth=False`, `allow_unit_test_scale=False`):
    - REQUIRES explicit `--authorize-cpu-campaign` (`cpu_campaign_authorized=false` by default).
    - REQUIRES explicit positive `--max-wall-seconds <APPROVED_CAP_SEC>`.
    - REQUIRES sealed, manifest-bound, protocol-matched, full-scale validation receipt (`VALIDATION_PASS`).
    - Segregates `v2_pdqx` shards in `pdq_campaign_v2_pdqx/shards/` (NEVER mixes with v1 `pdq_campaign/shards/`!)
      while linking prior benchmark ledgers so historical consumed wall time is preserved untouched.
    """
    from .media_pdq_fingerprint import (
        ISOLATION_PROTOCOL_V2,
        ISOLATION_PROTOCOL_V2_1,
        OldV3HealthWatcher,
        get_media_toolchain_versions,
        get_toolchain_digest_for_protocol,
        run_sharded_fingerprint_campaign,
        validate_isolation_protocol,
    )

    proto = validate_isolation_protocol(isolation_protocol)
    if not authorized and not allow_local_smoke_unauth:
        raise GateBlockedError(
            "CPU_CAMPAIGN_NOT_AUTHORIZED: `cpu_campaign_authorized=false` in frozen Codex addendum "
            "(9d583c91). Run `benchmark-fingerprints` + `validate-fingerprints` first and pass "
            "`--authorize-cpu-campaign --max-wall-seconds <cap>` after explicit approval."
        )

    if max_wall_seconds is not None and (not math.isfinite(float(max_wall_seconds)) or float(max_wall_seconds) <= 0.0):
        raise GateBlockedError(f"CPU_CAMPAIGN_CAP_INVALID: --max-wall-seconds must be finite and > 0, got {max_wall_seconds!r}")

    production_mode = bool(authorized) and (not allow_local_smoke_unauth) and (not allow_unit_test_scale)
    if production_mode:
        if max_wall_seconds is None:
            raise GateBlockedError(
                "CPU_CAMPAIGN_CAP_REQUIRED: production `extract-fingerprints` requires an explicit positive "
                "`--max-wall-seconds <APPROVED_CAP_SEC>` approved from real benchmark measurements."
            )
        if not require_validation_pass:
            raise GateBlockedError(
                "PRODUCTION_GATE_VIOLATION: cannot skip automatic scientific validation in production `extract-fingerprints`."
            )
        if disable_v3_guard_for_local_test:
            raise GateBlockedError(
                "PRODUCTION_GATE_VIOLATION: cannot disable S0 Old-V3 guard in production `extract-fingerprints`."
            )

    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    n_workers = _resolve_workers_option(wd, workers, auto_workers_from_receipt)
    proto_ok, goldens_ok = _verify_protocol_and_goldens(proto, pdq_backend_mode)
    manifest_sha = sha256_file(media_manifest_json)

    # Mandatory scientific validation receipt gate BEFORE decoding any clip (strict protocol match!)
    val_check: dict[str, Any] | None = None
    if require_validation_pass and not allow_local_smoke_unauth:
        expected_val_tc = get_toolchain_digest_for_protocol(
            get_media_toolchain_versions(isolation_protocol=proto),
            isolation_protocol=proto,
        )
        val_check = _verify_validation_gate_receipt(
            wd,
            manifest_sha,
            require_full_protocol_scale=production_mode,
            expected_toolchain_digest=expected_val_tc,
            expected_isolation_protocol=proto,
        )
        if not val_check["verified"]:
            raise GateBlockedError(
                "CPU_CAMPAIGN_VALIDATION_GATE_BLOCKED: automatic scientific validation receipt must pass "
                f"before full extraction (protocol={proto}, violations={val_check['violations']})."
            )

    records = _load_media_manifest_compact(media_manifest_json)

    hb_path = old_v3_heartbeat_path
    if hb_path is None and not disable_v3_guard_for_local_test:
        cfg_path = Path(server_paths_json) if server_paths_json else default_server_paths_config()
        if cfg_path.exists():
            hb_path = read_json(cfg_path).get("features", {}).get("old_v3_heartbeat_path")

    watcher = OldV3HealthWatcher(
        heartbeat_path=hb_path,
        whitelist_path=v3_whitelist_path,
        status_path=v3_status_path,
        terminal_receipt_path=v3_terminal_receipt_path,
        watchdog_path=v3_watchdog_path,
        disk_check_path=wd,
        min_free_disk_gib=min_free_disk_gib,
        check_interval_sec=60.0,
        allow_active_v3_overlap=allow_active_v3_overlap,
        v3_guard_enabled=not bool(disable_v3_guard_for_local_test),
    )
    paths = _protocol_work_paths(wd, proto)
    campaign_dir = paths["campaign_dir"]
    prior_ledgers = [
        campaign_dir / "cpu_budget_benchmark_ledger.json",
        campaign_dir / "cpu_budget_ledger.json",
    ]
    if proto in (ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1):
        prior_ledgers.append(paths["v1_benchmark_ledger"])
    if proto == ISOLATION_PROTOCOL_V2_1:
        prior_ledgers.append(paths["v2_benchmark_ledger"])
    res = run_sharded_fingerprint_campaign(
        items=records,
        output_dir=campaign_dir,
        shard_size=shard_size,
        workers=n_workers,
        max_wall_seconds=max_wall_seconds,
        per_clip_timeout_sec=per_clip_timeout_sec,
        max_clips=max_clips,
        backend_mode=pdq_backend_mode,
        isolation_protocol=proto,
        watcher=watcher,
        ledger_filename="cpu_budget_extract_ledger.json",
        budget_phase="full_extract",
        prior_ledger_paths=prior_ledgers,
        summary_filename="CAMPAIGN_SUMMARY_EXTRACT.json",
        max_ram_fraction=max_ram_fraction,
    )
    status_str = _fingerprint_campaign_status(res)
    budget_snap = res["cpu_budget_snapshot"]

    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_extract_fingerprints_receipt_v4",
            "isolation_protocol": proto,
            "generated_at_utc": utc_now_iso(),
            "status": status_str,
            "workers": n_workers,
            "auto_workers_from_receipt": bool(auto_workers_from_receipt),
            "per_worker_decode_threads": 1,
            "execution_scope": "production" if production_mode else "fixture_test_only",
            "production_eligible": bool(production_mode and status_str == "COMPLETE"),
            "production_authorized": bool(authorized),
            "authorized_wall_seconds": budget_snap.get("authorized_wall_seconds"),
            "budget_ledger_path": res["budget_ledger_path"],
            "peak_total_rss_gib": res.get("peak_total_rss_gib"),
            "prior_ledgers": budget_snap.get("prior_ledgers", []),
            "prior_cumulative_wall_seconds": budget_snap.get("prior_cumulative_wall_seconds", 0.0),
            "combined_cumulative_wall_seconds": budget_snap.get("combined_cumulative_wall_seconds", res["wall_seconds"]),
            "validation_gate_verified": bool(val_check["verified"]) if val_check is not None else False,
            "validation_full_protocol_scale": bool(val_check["full_protocol_scale"]) if val_check is not None else False,
            "validation_receipt_sha256": val_check["receipt_sha256"] if val_check is not None else None,
            "validation_report_sha256": val_check["report_sha256"] if val_check is not None else None,
            "outside_4h_pilot_clock": True,
            "gpu_used": False,
            "v3_touched": False,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": proto_ok["decision_sha256"],
            "isolation_addendum_sha256": proto_ok["addendum_sha256"],
            "isolation_addendum_v2_sha256": proto_ok.get("addendum_v2_sha256"),
            "isolation_addendum_v2_1_sha256": proto_ok.get("addendum_v2_1_sha256"),
            "pdq_backend_mode": pdq_backend_mode,
            "pdq_goldens_sha256": goldens_ok["goldens_sha256"],
            "media_manifest_sha256": manifest_sha,
            "shard_dir": str((campaign_dir / "shards").resolve()),
            "campaign_summary": res,
        }
    )
    if proto == ISOLATION_PROTOCOL_V2_1:
        _archive_prior_v1_receipt_if_needed(wd, "receipt_extract_fingerprints.json", "receipt_extract_fingerprints_v1_archive.json")
        _archive_prior_protocol_receipt_if_needed(wd, "receipt_extract_fingerprints.json", ISOLATION_PROTOCOL_V2, "receipt_extract_fingerprints_v2_pdqx_archive.json")
        atomic_write_json(_receipt_path(wd, "receipt_extract_fingerprints_v2_1_pdqx.json"), receipt)
    elif proto == ISOLATION_PROTOCOL_V2:
        _archive_prior_v1_receipt_if_needed(wd, "receipt_extract_fingerprints.json", "receipt_extract_fingerprints_v1_archive.json")
        atomic_write_json(_receipt_path(wd, "receipt_extract_fingerprints_v2_pdqx.json"), receipt)
    atomic_write_json(_receipt_path(wd, "receipt_extract_fingerprints.json"), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Entry 10: validate-fingerprints (Automatic Scientific Validation Suite)
# ---------------------------------------------------------------------------

def op_validate_fingerprints(
    *,
    work_dir: str | Path,
    media_manifest_json: str | Path,
    per_quartile: int = 50,
    subclip_count: int = 200,
    n_synth_neg_pairs: int = 10_000,
    n_real_alarm_pairs: int = 10_000,
    transforms: Sequence[str] | None = None,
    workers: int = 1,
    auto_workers_from_receipt: bool = False,
    max_wall_seconds: float | None = None,
    inherited_prior_wall_seconds: float = 0.0,
    prior_s3a_state_json: str | Path | None = None,
    reuse_shard_dir: str | Path | None = None,
    long_tail_warn_sec: float = 30.0,
    per_clip_timeout_sec: float = 180.0,
    keep_temp_videos: bool = False,
    isolation_protocol: str = "v1_pdq256",
    cohort_seed_prefix: str | None = None,
) -> dict[str, Any]:
    """Run Codex automatic scientific validation (200 stratified + 200 subclip + 8 transforms + 10k neg + shuffle).

    - Supports `v1_pdq256` and `v2_pdqx` (`PDQ-X v2`, fresh cohort seed `iso42-validation-v2|`,
      segregated directory `pdq_validation_v2_pdqx/` preserving failed v1 `pdq_validation/` intact!).
    - Automatically inherits prior S3a consumed wall time from `pdq_validation/cpu_budget_s3a_ledger.json`
      when running `v2_pdqx` if no explicit `--prior-s3a-state-json` was provided (NEVER resets S3a budget!).
    """
    from .media_pdq_fingerprint import (
        ISOLATION_PROTOCOL_V2,
        ISOLATION_PROTOCOL_V2_1,
        validate_isolation_protocol,
    )
    from .media_validation_suite import (
        ALL_POSITIVE_TRANSFORMS,
        ALLOWED_S3A_WORKER_COUNTS,
        run_automatic_scientific_validation,
        validate_s3a_workers,
    )
    from .protocol import verify_frozen_protocols_raw_bytes

    proto = validate_isolation_protocol(isolation_protocol)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    if auto_workers_from_receipt:
        resolved = _resolve_workers_option(wd, workers, True)
        # Clamp to largest allowed S3a worker count <= resolved (S3a allows 1,2,4,8,16)
        n_workers = max(w for w in ALLOWED_S3A_WORKER_COUNTS if w <= resolved)
    else:
        n_workers = validate_s3a_workers(workers)

    proto_ok = verify_frozen_protocols_raw_bytes(
        require_v2=(proto in (ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1)),
        require_v2_1=(proto == ISOLATION_PROTOCOL_V2_1),
    )
    records = _normalize_media_manifest_records(read_json(media_manifest_json))
    donor_records = [r for r in records if "donor" in r.get("roles", ["donor"]) and not r.get("is_protected_anchor", False)]

    paths = _protocol_work_paths(wd, proto)
    val_dir = paths["val_dir"]
    eff_shard_dir = Path(reuse_shard_dir) if reuse_shard_dir is not None else (paths["campaign_dir"] / "shards")
    eff_prior_state = prior_s3a_state_json
    if eff_prior_state is None:
        if proto == ISOLATION_PROTOCOL_V2_1:
            if paths["v2_val_ledger"].exists():
                eff_prior_state = paths["v2_val_ledger"]
            elif paths["v1_val_ledger"].exists():
                eff_prior_state = paths["v1_val_ledger"]
        elif proto == ISOLATION_PROTOCOL_V2 and paths["v1_val_ledger"].exists():
            eff_prior_state = paths["v1_val_ledger"]

    report = run_automatic_scientific_validation(
        donor_records,
        output_dir=val_dir,
        per_quartile=per_quartile,
        subclip_count=subclip_count,
        n_synth_neg_pairs=n_synth_neg_pairs,
        n_real_alarm_pairs=n_real_alarm_pairs,
        transforms_to_run=transforms or ALL_POSITIVE_TRANSFORMS,
        keep_temp_videos=keep_temp_videos,
        workers=n_workers,
        max_wall_seconds=max_wall_seconds,
        inherited_prior_wall_seconds=inherited_prior_wall_seconds,
        prior_s3a_state_json=eff_prior_state,
        reuse_shard_dir=eff_shard_dir if eff_shard_dir.exists() else None,
        long_tail_warn_sec=long_tail_warn_sec,
        per_clip_timeout_sec=per_clip_timeout_sec,
        isolation_protocol=proto,
        cohort_seed_prefix=cohort_seed_prefix,
    )

    is_full_protocol_scale = (
        per_quartile == 50
        and subclip_count == 200
        and n_synth_neg_pairs == 10_000
        and n_real_alarm_pairs == 10_000
        and set(transforms or ALL_POSITIVE_TRANSFORMS) == set(ALL_POSITIVE_TRANSFORMS)
    )

    rep_path = val_dir / "PDQ_VALIDATION_REPORT.json"
    rep_exists = rep_path.exists() and report.get("status") != "PAUSED_BUDGET_CAP"
    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_validate_fingerprints_receipt_v3",
            "isolation_protocol": proto,
            "cohort_seed_prefix": report.get("cohort_seed_prefix"),
            "generated_at_utc": utc_now_iso(),
            "status": report["status"],
            "workers": n_workers,
            "auto_workers_from_receipt": bool(auto_workers_from_receipt),
            "per_worker_decode_threads": 1,
            "execution_scope": "production" if is_full_protocol_scale else "fixture_test_only",
            "production_eligible": bool(is_full_protocol_scale and report["all_gates_passed"]),
            "all_gates_passed": bool(report["all_gates_passed"]),
            "full_protocol_scale": bool(is_full_protocol_scale),
            "failed_gates": report["failed_gates"],
            "outside_4h_pilot_clock": True,
            "gpu_used": False,
            "v3_touched": False,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": proto_ok["decision_sha256"],
            "isolation_addendum_sha256": proto_ok["addendum_sha256"],
            "isolation_addendum_v2_sha256": proto_ok.get("addendum_v2_sha256"),
            "isolation_addendum_v2_1_sha256": proto_ok.get("addendum_v2_1_sha256"),
            "toolchain_digest": report.get("toolchain_digest"),
            "media_manifest_sha256": sha256_file(media_manifest_json),
            "report_path": str(rep_path.resolve()) if rep_exists else None,
            "report_sha256": sha256_file(rep_path) if rep_exists else None,
            "live_progress_path": str((val_dir / "S3A_LIVE_PROGRESS.json").resolve()),
            "legacy_recovery_audit_path": str((val_dir / "S3A_LEGACY_RECOVERY_AUDIT.json").resolve()),
            "budget_ledger_path": str((val_dir / "cpu_budget_s3a_ledger.json").resolve()),
            "execution_telemetry": report.get("execution_telemetry"),
        }
    )
    if proto == ISOLATION_PROTOCOL_V2_1:
        _archive_prior_v1_receipt_if_needed(
            wd,
            "receipt_validate_fingerprints.json",
            "receipt_validate_fingerprints_v1_failed_archive.json",
        )
        _archive_prior_protocol_receipt_if_needed(
            wd,
            "receipt_validate_fingerprints.json",
            ISOLATION_PROTOCOL_V2,
            "receipt_validate_fingerprints_v2_pdqx_failed_archive.json",
        )
        atomic_write_json(_receipt_path(wd, "receipt_validate_fingerprints_v2_1_pdqx.json"), receipt)
    elif proto == ISOLATION_PROTOCOL_V2:
        _archive_prior_v1_receipt_if_needed(
            wd,
            "receipt_validate_fingerprints.json",
            "receipt_validate_fingerprints_v1_failed_archive.json",
        )
        atomic_write_json(_receipt_path(wd, "receipt_validate_fingerprints_v2_pdqx.json"), receipt)
    atomic_write_json(_receipt_path(wd, "receipt_validate_fingerprints.json"), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Entry 11: run-pdq-isolation (D04 Strict Gates + D05 Streaming SQLite MIH/Closure)
# ---------------------------------------------------------------------------

def op_run_pdq_isolation(
    *,
    work_dir: str | Path,
    media_manifest_json: str | Path,
    shard_dir: str | Path | None = None,
    target_small: int = 100_000,
    target_large: int = 500_000,
    msvd_manifest_json: str | Path | None = None,
    require_validation_pass: bool = True,
    allow_unit_test_scale: bool = False,
    db_chunk_frames: int = 2_000_000,
    workers: int = 1,
    auto_workers_from_receipt: bool = False,
    parallel_mih_query: bool = True,
    max_wall_seconds: float | None = None,
    brute_force_sample_size: int = 64,
    isolation_protocol: str = "v1_pdq256",
) -> dict[str, Any]:
    """Execute complete D04/D05 PDQ/PDQ-X streaming MIH indexing, temporal verification, closure & 42-A feasibility.

    Production mode (`allow_unit_test_scale=False`):
    - REJECTS skipping validation, shrunk validation scale, shrunk 100K/500K targets, empty brute-force queries,
      mismatched protocol shards/receipts, or unverified/forged validation receipts.
    - NEVER accepts a bare boolean self-report for MSVD; requires actual `msvd_manifest_json` file audit.
    """
    from .closure_store import run_sharded_streaming_pdq_isolation
    from .cpu_budget import PersistentCPUBudget
    from .media_near_dup_index import (
        build_42a_closure_chain,
        build_aux_crop90_mih_index_for_protocol,
        build_narrow_mih_index_for_protocol,
        build_wide_mih_index_for_protocol,
        verify_mih_recall_against_brute_force,
    )
    from .media_pdq_fingerprint import (
        ISOLATION_PROTOCOL_V2,
        ISOLATION_PROTOCOL_V2_1,
        get_media_toolchain_versions,
        get_toolchain_digest_for_protocol,
        load_fingerprint_shards,
        protocol_has_crop90_view,
        validate_isolation_protocol,
    )
    from .protocol import verify_frozen_protocols_raw_bytes

    proto = validate_isolation_protocol(isolation_protocol)
    has_c90 = protocol_has_crop90_view(proto)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    n_workers = _resolve_workers_option(wd, workers, auto_workers_from_receipt)
    proto_ok = verify_frozen_protocols_raw_bytes(
        require_v2=(proto in (ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1)),
        require_v2_1=(proto == ISOLATION_PROTOCOL_V2_1),
    )
    manifest_sha = sha256_file(media_manifest_json)
    production_mode = not bool(allow_unit_test_scale)
    paths = _protocol_work_paths(wd, proto)

    blockers: list[str] = []

    if production_mode:
        if not require_validation_pass:
            raise GateBlockedError("PRODUCTION_GATE_VIOLATION: cannot skip automatic scientific validation in production mode.")
        if int(target_small) != 100_000 or int(target_large) != 500_000:
            raise GateBlockedError(
                f"PRODUCTION_GATE_VIOLATION: shrunk chain targets ({target_small}, {target_large}) forbidden in production mode."
            )

    # D04: Cryptographically verify sealed validation receipt + underlying report + manifest & protocol binding!
    expected_val_tc = get_toolchain_digest_for_protocol(
        get_media_toolchain_versions(isolation_protocol=proto),
        isolation_protocol=proto,
    )
    val_chk = _verify_validation_gate_receipt(
        wd,
        manifest_sha,
        require_full_protocol_scale=production_mode,
        expected_toolchain_digest=expected_val_tc,
        expected_isolation_protocol=proto,
    )
    val_passed = bool(val_chk["verified"])
    val_full_scale = bool(val_chk["full_protocol_scale"])
    val_violations = list(val_chk["violations"])

    if require_validation_pass and not val_passed:
        blockers.append(f"AUTOMATIC_SCIENTIFIC_VALIDATION_NOT_PASSED:{val_violations}")

    # Real MSVD manifest verification (NEVER bare boolean self-report!)
    msvd_manifest_verified = False
    msvd_manifest_sha = None
    if msvd_manifest_json is not None:
        mp = Path(msvd_manifest_json)
        if not mp.exists():
            blockers.append(f"MSVD_MANIFEST_NOT_FOUND:{mp}")
        else:
            msvd_manifest_sha = sha256_file(mp)
            msvd_recs = _normalize_media_manifest_records(read_json(mp))
            msvd_ids = {str(r["clip_id"]) for r in msvd_recs if r.get("clip_id")}
            if not msvd_ids:
                blockers.append("MSVD_MANIFEST_EMPTY")
            else:
                msvd_manifest_verified = True

    sd = Path(shard_dir) if shard_dir else (paths["campaign_dir"] / "shards")
    loaded = load_fingerprint_shards(sd, expected_isolation_protocol=proto)
    manifest_clips = _load_media_manifest_compact(media_manifest_json)
    manifest_by_id = {str(c["clip_id"]): c for c in manifest_clips}
    del manifest_clips
    gc.collect()

    shard_by_id: dict[str, tuple[int, dict[str, Any]]] = {}
    for idx, cmeta in enumerate(loaded["clips"]):
        shard_by_id[str(cmeta["clip_id"])] = (idx, cmeta)

    merged_clips: list[dict[str, Any]] = []
    orig_parts: list[np.ndarray] = []
    mir_parts: list[np.ndarray] = []
    c90_orig_parts: list[np.ndarray] = []
    c90_mir_parts: list[np.ndarray] = []
    pts_parts: list[np.ndarray] = []
    offsets: list[int] = [0]
    cur_off = 0

    for cid, mrec in manifest_by_id.items():
        if cid in shard_by_id:
            s_idx, cmeta = shard_by_id[cid]
            s, e = int(loaded["clip_offsets"][s_idx]), int(loaded["clip_offsets"][s_idx + 1])
            orig_parts.append(loaded["orig_hashes"][s:e])
            mir_parts.append(loaded["mirror_hashes"][s:e])
            if has_c90:
                if loaded.get("crop90_orig_hashes") is None or loaded.get("crop90_mirror_hashes") is None:
                    raise RuntimeError("INTEGRITY_HOLD: v2_1_pdqx shards missing crop90 arrays")
                c90_orig_parts.append(loaded["crop90_orig_hashes"][s:e])
                c90_mir_parts.append(loaded["crop90_mirror_hashes"][s:e])
            pts_parts.append(loaded["pts"][s:e])
            cur_off += (e - s)
            offsets.append(cur_off)
            merged_clips.append(
                {
                    "clip_id": cid,
                    "roles": list(mrec.get("roles", ["donor"])),
                    "canonical_source_key": cmeta.get("canonical_source_key") or mrec.get("canonical_source_key"),
                    "file_sha256": cmeta.get("file_sha256"),
                    "file_valid": cmeta.get("decode_status") == "OK",
                    "fingerprint_status": cmeta.get("fingerprint_status", "UNCHECKED"),
                    "duration_sec": float(cmeta.get("duration_sec", mrec.get("duration_sec", 0.0))),
                }
            )
        else:
            offsets.append(cur_off)
            merged_clips.append(
                {
                    "clip_id": cid,
                    "roles": list(mrec.get("roles", ["donor"])),
                    "canonical_source_key": mrec.get("canonical_source_key"),
                    "file_sha256": None,
                    "file_valid": False,
                    "fingerprint_status": "UNCHECKED",
                    "duration_sec": float(mrec.get("duration_sec", 0.0)),
                }
            )

    all_orig = np.concatenate(orig_parts, axis=0) if orig_parts else np.zeros((0, 32), dtype=np.uint8)
    all_mir = np.concatenate(mir_parts, axis=0) if mir_parts else np.zeros((0, 32), dtype=np.uint8)
    all_c90_orig = (
        (np.concatenate(c90_orig_parts, axis=0) if c90_orig_parts else np.zeros((0, 32), dtype=np.uint8))
        if has_c90
        else None
    )
    all_c90_mir = (
        (np.concatenate(c90_mir_parts, axis=0) if c90_mir_parts else np.zeros((0, 32), dtype=np.uint8))
        if has_c90
        else None
    )
    all_pts = np.concatenate(pts_parts, axis=0) if pts_parts else np.zeros((0,), dtype=np.float32)
    clip_offsets = np.asarray(offsets, dtype=np.int64)

    # D04: Non-empty brute-force MIH recall self-audit across ALL active MIH geometries!
    n_fr_total = int(all_orig.shape[0])
    bf_n = min(int(brute_force_sample_size), n_fr_total)
    bf_aux: dict[str, Any] | None = None
    if bf_n > 0:
        sample_fids = np.linspace(0, n_fr_total - 1, bf_n, dtype=np.int64)
        sample_db_n = min(2048, n_fr_total)
        sample_db_fids = np.linspace(0, n_fr_total - 1, sample_db_n, dtype=np.int64)
        sample_db = all_orig[sample_db_fids]
        sample_f2c = np.arange(sample_db_n, dtype=np.int32)
        bf_wide = verify_mih_recall_against_brute_force(
            build_wide_mih_index_for_protocol(sample_db, sample_f2c, isolation_protocol=proto),
            all_orig[sample_fids],
        )
        bf_narrow = verify_mih_recall_against_brute_force(
            build_narrow_mih_index_for_protocol(sample_db, sample_f2c, isolation_protocol=proto),
            all_orig[sample_fids],
        )
        if has_c90 and all_c90_orig is not None:
            bf_aux = verify_mih_recall_against_brute_force(
                build_aux_crop90_mih_index_for_protocol(
                    all_c90_orig[sample_db_fids], sample_f2c, isolation_protocol=proto
                ),
                all_orig[sample_fids],
            )
    else:
        bf_wide = {"passed_100pct_recall": False, "recall": 0.0, "n_queries": 0}
        bf_narrow = {"passed_100pct_recall": False, "recall": 0.0, "n_queries": 0}
        if has_c90:
            bf_aux = {"passed_100pct_recall": False, "recall": 0.0, "n_queries": 0}
        blockers.append("EMPTY_BRUTE_FORCE_RECALL_AUDIT:zero_indexed_frames")

    campaign_dir = paths["campaign_dir"]
    prior_ledgers = [
        campaign_dir / "cpu_budget_benchmark_ledger.json",
        campaign_dir / "cpu_budget_extract_ledger.json",
        campaign_dir / "cpu_budget_ledger.json",
    ]
    if proto in (ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1):
        prior_ledgers.append(paths["v1_benchmark_ledger"])
    if proto == ISOLATION_PROTOCOL_V2_1:
        prior_ledgers.append(paths["v2_benchmark_ledger"])
    cpu_budget = PersistentCPUBudget(
        campaign_dir / "cpu_budget_closure_ledger.json",
        max_wall_seconds=max_wall_seconds,
        phase="pdq_closure",
        prior_ledger_paths=prior_ledgers,
    )
    closure = run_sharded_streaming_pdq_isolation(
        merged_clips,
        orig_hashes=all_orig,
        mirror_hashes=all_mir,
        pts=all_pts,
        clip_offsets=clip_offsets,
        store_db_path=paths["closure_db"],
        db_chunk_frames=db_chunk_frames,
        include_narrow_donor_index=True,
        msvd_manifest_verified=msvd_manifest_verified,
        cpu_budget=cpu_budget,
        workers=n_workers,
        parallel_mih_query=parallel_mih_query,
        isolation_protocol=proto,
        crop90_orig_hashes=all_c90_orig,
        crop90_mirror_hashes=all_c90_mir,
    )
    chain_feas = build_42a_closure_chain(
        closure,
        target_small=target_small,
        target_large=target_large,
    )

    if closure["counts"]["anchor_fp_pass_rate"] < 1.0:
        blockers.append(
            f"PROTECTED_ANCHOR_FP_PASS_RATE_BELOW_100PCT:{closure['counts']['anchor_fp_ok']}/{closure['counts']['anchor_total']}"
        )
    mih_all_ok = bool(bf_wide["passed_100pct_recall"] and bf_narrow["passed_100pct_recall"] and (bf_aux is None or bf_aux["passed_100pct_recall"]))
    if not mih_all_ok:
        blockers.append("MIH_BRUTE_FORCE_RECALL_BELOW_100PCT")
    if not closure["closure_exhausted"]:
        blockers.append("CLOSURE_NOT_EXHAUSTED")
    if not chain_feas["feasible"]:
        blockers.append(
            f"42A_CHAIN_INFEASIBLE:eligible_dedup_clips={chain_feas['total_eligible_dedup_clips']}<target_large={target_large}"
        )

    status = STATUS_ISOLATION_VERIFIED if not blockers else STATUS_DATA_ISOLATION_BLOCKED
    artifacts_dir = wd / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    full_path = artifacts_dir / "pdq_isolation_closure_full.json"
    bf_audit_payload: dict[str, Any] = {"wide": bf_wide, "narrow": bf_narrow}
    if bf_aux is not None:
        bf_audit_payload["aux_crop90"] = bf_aux
    full_payload = {
        "isolation_protocol": proto,
        "closure": closure,
        "chain_feasibility": chain_feas,
        "mih_brute_force_audit": bf_audit_payload,
    }
    atomic_write_json(full_path, full_payload)

    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_pdq_isolation_receipt_v3",
            "isolation_protocol": proto,
            "generated_at_utc": utc_now_iso(),
            "status": status,
            "workers": n_workers,
            "auto_workers_from_receipt": bool(auto_workers_from_receipt),
            "parallel_mih_query": bool(parallel_mih_query),
            "execution_scope": "production" if production_mode else "fixture_test_only",
            "production_eligible": bool(production_mode and status == STATUS_ISOLATION_VERIFIED),
            "blockers": blockers,
            "validation_passed": val_passed,
            "validation_full_protocol_scale": val_full_scale,
            "validation_violations": val_violations,
            "msvd_manifest_verified": bool(msvd_manifest_verified),
            "msvd_manifest_sha256": msvd_manifest_sha,
            "outside_4h_pilot_clock": True,
            "gpu_used": False,
            "v3_touched": False,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": proto_ok["decision_sha256"],
            "isolation_addendum_sha256": proto_ok["addendum_sha256"],
            "isolation_addendum_v2_sha256": proto_ok.get("addendum_v2_sha256"),
            "isolation_addendum_v2_1_sha256": proto_ok.get("addendum_v2_1_sha256"),
            "media_manifest_sha256": manifest_sha,
            "shard_dir": str(sd.resolve()),
            "counts": closure["counts"],
            "capacity_model": closure.get("capacity_model"),
            "mih_100pct_recall_verified": mih_all_ok,
            "chain_feasible": bool(chain_feas["feasible"]),
            "chain_strict_nesting_verified": bool(chain_feas["strict_nesting_verified"]),
            "full_closure_path": str(full_path.resolve()),
            "full_closure_sha256": sha256_file(full_path),
        }
    )
    if proto == ISOLATION_PROTOCOL_V2_1:
        atomic_write_json(_receipt_path(wd, "receipt_pdq_isolation_v2_1_pdqx.json"), receipt)
    elif proto == ISOLATION_PROTOCOL_V2:
        atomic_write_json(_receipt_path(wd, "receipt_pdq_isolation_v2_pdqx.json"), receipt)
    atomic_write_json(_receipt_path(wd, "receipt_pdq_isolation.json"), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Entry 12 (D06): build-formal-from-pdq (Starts 4h Continuous Clock + Single Authoritative Path!)
# ---------------------------------------------------------------------------

def op_build_formal_from_pdq_closure(
    *,
    work_dir: str | Path,
    donor_rows: Sequence[Mapping[str, Any]] | None = None,
    e_ids: Sequence[str] | None = None,
    e_matrix: np.ndarray | None = None,
    server_paths_json: str | Path | None = None,
    n_pilot_sources: int = N_PILOT_SOURCES,
    n_calibration_sources: int = N_CALIBRATION_SOURCES,
    target_small: int = 100_000,
    target_large: int = 500_000,
    require_production_receipt: bool = True,
) -> dict[str, Any]:
    """D06 + S5: Start continuous 4h budget clock BEFORE re-verifying sealed PDQ bundle, then build 128+8 & 100K->500K.

    Writes `receipt_cohort_chain.json` + `artifacts/frozen_cohort_128_plus_8.json` + `artifacts/nested_chain_full.json`
    with cryptographic parent link to `receipt_pdq_isolation.json` (zero bypass to stale legacy isolation!).
    """
    from .cohort_chain import build_formal_cohort_and_chain_from_pdq_closure

    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)

    # S5 / D09: Continuous 4-hour clock starts BEFORE formal isolation bundle re-verification!
    ledger = ContinuousBudgetLedger(_receipt_path(wd, "pilot_budget_ledger.json"))
    ledger.check_hard_limits(stage="formal_pdq_bundle_reverify_start")
    ledger.record_stage_event("formal_pdq_bundle_reverify_start", {"require_production_receipt": require_production_receipt})

    pdq_r = verify_sealed_receipt(wd, "receipt_pdq_isolation.json", gate_label="FORMAL_FROM_PDQ")

    full_path = Path(str(pdq_r.get("full_closure_path", "")))
    if not full_path.exists() or sha256_file(full_path) != str(pdq_r.get("full_closure_sha256")):
        raise GateBlockedError("DATA_ISOLATION_BLOCKED: pdq_isolation_closure_full.json missing or SHA256 mismatch.")
    full_obj = read_json(full_path)
    pdq_closure = full_obj["closure"]

    if donor_rows is None or e_ids is None:
        cfg_path = Path(server_paths_json) if server_paths_json else default_server_paths_config()
        cfg = read_json(cfg_path)
        ft = cfg["features"]
        donor_rows = load_videoufo_csv_streaming(ft["videoufo_csv_path"])
        e_ids = [ln.strip() for ln in Path(ft["E_videoufo_ids_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]

    built = build_formal_cohort_and_chain_from_pdq_closure(
        pdq_receipt=pdq_r,
        pdq_closure=pdq_closure,
        donor_rows=donor_rows,
        e_ids=e_ids,
        e_matrix=e_matrix,
        n_pilot_sources=n_pilot_sources,
        n_calibration_sources=n_calibration_sources,
        target_small=target_small,
        target_large=target_large,
        require_production_receipt=require_production_receipt,
    )

    art_dir = wd / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = art_dir / "frozen_cohort_128_plus_8.json"
    chain_full_path = art_dir / "nested_chain_full.json"
    chain_sum_path = art_dir / "nested_chain_summary.json"

    atomic_write_json(cohort_path, built["cohort"])
    atomic_write_json(chain_full_path, built["chain"])
    chain_summary = {
        k: v
        for k, v in built["chain"].items()
        if k not in {"small_clip_ids", "large_clip_ids", "small_unique_texts", "large_unique_texts", "small_membership_mask"}
    }
    atomic_write_json(chain_sum_path, chain_summary)

    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_cohort_chain_receipt_v3_from_pdq",
            "generated_at_utc": utc_now_iso(),
            "status": "BUILT_VERIFIED",
            "execution_scope": "production" if require_production_receipt else "fixture_test_only",
            "production_eligible": bool(require_production_receipt),
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": FROZEN_DECISION_SHA256,
            "parent_pdq_receipt_sha256": pdq_r["receipt_sha256"],
            "isolation_audit_sha256": pdq_r["full_closure_sha256"],
            "cohort_sha256": built["cohort"]["cohort_sha256"],
            "chain_sha256": built["chain"]["chain_sha256"],
            "n_pilot_sources": built["cohort"]["n_pilot_sources"],
            "n_calibration_sources": built["cohort"]["n_calibration_sources"],
            "small_n_clips": built["chain"]["small_n_clips"],
            "large_n_clips": built["chain"]["large_n_clips"],
            "strict_nesting_verified": built["chain"]["strict_nesting_verified"],
            "inside_4h_continuous_clock": True,
            "budget_elapsed_seconds": round(ledger.elapsed_seconds(), 4),
        }
    )
    atomic_write_json(_receipt_path(wd, "receipt_cohort_chain.json"), receipt)
    ledger.record_stage_event("formal_cohort_chain_from_pdq_done", {"chain_sha256": receipt["chain_sha256"]})
    return receipt


# ---------------------------------------------------------------------------
# Entry 13 & 14: Accelerated Exact GPU/CPU S4 Benchmark & Gated Execution
# ---------------------------------------------------------------------------

def _load_and_merge_shards_for_s4(
    *,
    media_manifest_json: str | Path,
    shard_dir: str | Path,
    isolation_protocol: str,
) -> dict[str, Any]:
    """Read-only load of verified S3b shards merged with manifest clip roles & metadata."""
    from .media_pdq_fingerprint import load_fingerprint_shards, protocol_has_crop90_view

    has_c90 = protocol_has_crop90_view(isolation_protocol)
    loaded = load_fingerprint_shards(shard_dir, expected_isolation_protocol=isolation_protocol)
    manifest_clips = _load_media_manifest_compact(media_manifest_json)
    manifest_by_id = {str(c["clip_id"]): c for c in manifest_clips}
    del manifest_clips
    gc.collect()

    shard_by_id: dict[str, tuple[int, dict[str, Any]]] = {}
    for idx, cmeta in enumerate(loaded["clips"]):
        shard_by_id[str(cmeta["clip_id"])] = (idx, cmeta)

    merged_clips: list[dict[str, Any]] = []
    orig_parts: list[np.ndarray] = []
    mir_parts: list[np.ndarray] = []
    c90_orig_parts: list[np.ndarray] = []
    c90_mir_parts: list[np.ndarray] = []
    pts_parts: list[np.ndarray] = []
    offsets: list[int] = [0]
    cur_off = 0

    for cid, mrec in manifest_by_id.items():
        if cid in shard_by_id:
            s_idx, cmeta = shard_by_id[cid]
            s, e = int(loaded["clip_offsets"][s_idx]), int(loaded["clip_offsets"][s_idx + 1])
            orig_parts.append(loaded["orig_hashes"][s:e])
            mir_parts.append(loaded["mirror_hashes"][s:e])
            if has_c90:
                if loaded.get("crop90_orig_hashes") is None or loaded.get("crop90_mirror_hashes") is None:
                    raise RuntimeError("INTEGRITY_HOLD: v2_1_pdqx shards missing crop90 arrays")
                c90_orig_parts.append(loaded["crop90_orig_hashes"][s:e])
                c90_mir_parts.append(loaded["crop90_mirror_hashes"][s:e])
            pts_parts.append(loaded["pts"][s:e])
            cur_off += (e - s)
            offsets.append(cur_off)
            merged_clips.append(
                {
                    "clip_id": cid,
                    "roles": list(mrec.get("roles", ["donor"])),
                    "canonical_source_key": cmeta.get("canonical_source_key") or mrec.get("canonical_source_key"),
                    "file_sha256": cmeta.get("file_sha256"),
                    "file_valid": cmeta.get("decode_status") == "OK",
                    "fingerprint_status": cmeta.get("fingerprint_status", "UNCHECKED"),
                    "duration_sec": float(cmeta.get("duration_sec", mrec.get("duration_sec", 0.0))),
                }
            )
        else:
            offsets.append(cur_off)
            merged_clips.append(
                {
                    "clip_id": cid,
                    "roles": list(mrec.get("roles", ["donor"])),
                    "canonical_source_key": mrec.get("canonical_source_key"),
                    "file_sha256": None,
                    "file_valid": False,
                    "fingerprint_status": "UNCHECKED",
                    "duration_sec": float(mrec.get("duration_sec", 0.0)),
                }
            )

    del loaded, shard_by_id, manifest_by_id
    gc.collect()

    all_orig = np.concatenate(orig_parts, axis=0) if orig_parts else np.zeros((0, 32), dtype=np.uint8)
    all_mir = np.concatenate(mir_parts, axis=0) if mir_parts else np.zeros((0, 32), dtype=np.uint8)
    all_c90_orig = (
        (np.concatenate(c90_orig_parts, axis=0) if c90_orig_parts else np.zeros((0, 32), dtype=np.uint8))
        if has_c90
        else None
    )
    all_c90_mir = (
        (np.concatenate(c90_mir_parts, axis=0) if c90_mir_parts else np.zeros((0, 32), dtype=np.uint8))
        if has_c90
        else None
    )
    all_pts = np.concatenate(pts_parts, axis=0) if pts_parts else np.zeros((0,), dtype=np.float32)
    clip_offsets = np.asarray(offsets, dtype=np.int64)
    return {
        "clips": merged_clips,
        "orig_hashes": all_orig,
        "mirror_hashes": all_mir,
        "crop90_orig_hashes": all_c90_orig,
        "crop90_mirror_hashes": all_c90_mir,
        "pts": all_pts,
        "clip_offsets": clip_offsets,
    }


def _slice_s4_corpus_subset(
    corpus: Mapping[str, Any],
    selected_indices: Sequence[int],
) -> dict[str, Any]:
    """Deterministically slice a compact S4 sub-corpus preserving exact per-clip arrays."""
    clips = corpus["clips"]
    offs = corpus["clip_offsets"]
    orig = corpus["orig_hashes"]
    mir = corpus["mirror_hashes"]
    c90o = corpus["crop90_orig_hashes"]
    c90m = corpus["crop90_mirror_hashes"]
    pts = corpus["pts"]

    sub_clips = []
    op, mp, c90op, c90mp, pp = [], [], [], [], []
    sub_offs = [0]
    cur = 0
    for idx in selected_indices:
        sub_clips.append(clips[idx])
        s, e = int(offs[idx]), int(offs[idx + 1])
        op.append(orig[s:e])
        mp.append(mir[s:e])
        if c90o is not None and c90m is not None:
            c90op.append(c90o[s:e])
            c90mp.append(c90m[s:e])
        pp.append(pts[s:e])
        cur += (e - s)
        sub_offs.append(cur)

    return {
        "clips": sub_clips,
        "orig_hashes": np.concatenate(op, axis=0) if op else np.zeros((0, 32), dtype=np.uint8),
        "mirror_hashes": np.concatenate(mp, axis=0) if mp else np.zeros((0, 32), dtype=np.uint8),
        "crop90_orig_hashes": (
            (np.concatenate(c90op, axis=0) if c90op else np.zeros((0, 32), dtype=np.uint8)) if c90o is not None else None
        ),
        "crop90_mirror_hashes": (
            (np.concatenate(c90mp, axis=0) if c90mp else np.zeros((0, 32), dtype=np.uint8)) if c90m is not None else None
        ),
        "pts": np.concatenate(pp, axis=0) if pp else np.zeros((0,), dtype=np.float32),
        "clip_offsets": np.asarray(sub_offs, dtype=np.int64),
    }


def _select_stratified_s4_indices(
    clips: Sequence[Mapping[str, Any]],
    target_n: int,
    *,
    max_anchor_fraction: float = 0.10,
) -> list[int]:
    """Deterministic stratified selection across protected anchors and donors (ordered by SHA256)."""
    from .media_near_dup_index import PROTECTED_ANCHOR_ROLES

    anchors: list[tuple[str, int]] = []
    donors: list[tuple[str, int]] = []
    for i, c in enumerate(clips):
        if c.get("fingerprint_status") != "OK" or not bool(c.get("file_valid", True)):
            continue
        roles = set(c.get("roles", ["donor"]))
        hk = sha256_text(f"s4-accel-bench|{c['clip_id']}")
        if roles & PROTECTED_ANCHOR_ROLES:
            anchors.append((hk, i))
        else:
            donors.append((hk, i))
    anchors.sort()
    donors.sort()

    n_tot = min(int(target_n), len(anchors) + len(donors))
    n_anc = min(len(anchors), max(1 if anchors else 0, int(round(n_tot * max_anchor_fraction))))
    n_don = min(len(donors), n_tot - n_anc)
    if n_anc + n_don < n_tot:
        n_anc = min(len(anchors), n_tot - n_don)
    chosen = [idx for _, idx in anchors[:n_anc]] + [idx for _, idx in donors[:n_don]]
    chosen.sort()
    return chosen


def op_benchmark_s4_accel(
    *,
    work_dir: str | Path,
    out_dir: str | Path,
    media_manifest_json: str | Path,
    shard_dir: str | Path | None = None,
    legacy_store_db_path: str | Path | None = None,
    isolation_protocol: str = "v2_1_pdqx",
    device: str = "auto",
    allow_cuda_ext: bool = True,
    cuda_build_dir: str | Path | None = None,
    workers: int = 8,
    equiv_n_clips: int = 2000,
    scale_sizes: Sequence[int] = (5000, 20000, 100000),
    query_block_frames: int = 1_000_000,
    gpu_lock_path: str | Path = DEFAULT_SHARED_GPU_LOCK_PATH,
    max_vram_gib_gate: float = 24.0,
    max_rss_gib_gate: float = 48.0,
) -> dict[str, Any]:
    """Read-only server acceptance & multi-scale throughput benchmark for S4 GPU/CPU exact acceleration.

    NEVER touches running legacy S4, legacy SQLite, or legacy ledgers; writes strictly inside `out_dir`.
    Executes G_ACCEL_1 (kernel self-test), G_ACCEL_2 (real-media CPU vs GPU bit-exact equivalence),
    G_ACCEL_3 (multi-scale real-media throughput, VRAM/RAM/disk, hot buckets & measured-scaling ETA),
    and G_ACCEL_4 (crash-resume equivalence).
    """
    import time as _time

    from .closure_store import run_sharded_streaming_pdq_isolation
    from .media_pdq_fingerprint import ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1, validate_isolation_protocol
    from .mp_runtime import validate_workers
    from .protocol import load_s4_accel_addendum, verify_frozen_protocols_raw_bytes
    from .s4_accel_closure import (
        audit_legacy_sqlite_store_readonly,
        compare_closures_bit_exact,
        run_accelerated_exact_pdq_isolation,
    )
    from .s4_gpu_kernels import select_s4_kernel_backend, verify_s4_kernel_backend_equivalence

    proto = validate_isolation_protocol(isolation_protocol)
    n_workers = validate_workers(workers)
    wd = Path(work_dir)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    proto_ok = verify_frozen_protocols_raw_bytes(
        require_v2=(proto in (ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1)),
        require_v2_1=(proto == ISOLATION_PROTOCOL_V2_1),
    )
    _, accel_add_sha = load_s4_accel_addendum()

    runtime = select_s4_kernel_backend(
        device=device,
        allow_cuda_ext=allow_cuda_ext,
        cuda_build_dir=cuda_build_dir,
    )

    lock_cm = SharedGPULockGuard(gpu_lock_path) if runtime.gpu_used else contextlib.nullcontext()
    with lock_cm:
        # G_ACCEL_1: Kernel equivalence self-test on target device
        g1_self_test = verify_s4_kernel_backend_equivalence(runtime)

        paths = _protocol_work_paths(wd, proto)
        sd = Path(shard_dir) if shard_dir else (paths["campaign_dir"] / "shards")
        legacy_db = Path(legacy_store_db_path) if legacy_store_db_path else paths["closure_db"]
        legacy_ro_snapshot = audit_legacy_sqlite_store_readonly(legacy_db)

        t_load0 = _time.perf_counter()
        corpus = _load_and_merge_shards_for_s4(
            media_manifest_json=media_manifest_json,
            shard_dir=sd,
            isolation_protocol=proto,
        )
        load_sec = _time.perf_counter() - t_load0
        total_corpus_clips = len(corpus["clips"])
        total_corpus_frames = int(corpus["orig_hashes"].shape[0])

        # G_ACCEL_2: Real-media bit-exact equivalence (CPU reference vs Accelerated)
        eq_indices = _select_stratified_s4_indices(corpus["clips"], equiv_n_clips)
        eq_sub = _slice_s4_corpus_subset(corpus, eq_indices)
        eq_frames = int(eq_sub["orig_hashes"].shape[0])

        t_cpu0 = _time.perf_counter()
        ref_closure = run_sharded_streaming_pdq_isolation(
            eq_sub["clips"],
            orig_hashes=eq_sub["orig_hashes"],
            mirror_hashes=eq_sub["mirror_hashes"],
            pts=eq_sub["pts"],
            clip_offsets=eq_sub["clip_offsets"],
            store_db_path=od / "equiv_cpu_ref.sqlite",
            db_chunk_frames=max(50_000, eq_frames // 2 + 1),
            include_narrow_donor_index=True,
            workers=min(8, n_workers),
            isolation_protocol=proto,
            crop90_orig_hashes=eq_sub["crop90_orig_hashes"],
            crop90_mirror_hashes=eq_sub["crop90_mirror_hashes"],
        )
        cpu_equiv_sec = _time.perf_counter() - t_cpu0

        t_acc0 = _time.perf_counter()
        acc_closure = run_accelerated_exact_pdq_isolation(
            eq_sub["clips"],
            orig_hashes=eq_sub["orig_hashes"],
            mirror_hashes=eq_sub["mirror_hashes"],
            pts=eq_sub["pts"],
            clip_offsets=eq_sub["clip_offsets"],
            store_db_path=od / "equiv_accel.sqlite",
            live_progress_path=od / "equiv_live_progress.json",
            include_narrow_donor_index=True,
            isolation_protocol=proto,
            crop90_orig_hashes=eq_sub["crop90_orig_hashes"],
            crop90_mirror_hashes=eq_sub["crop90_mirror_hashes"],
            device=device,
            allow_cuda_ext=allow_cuda_ext,
            cuda_build_dir=cuda_build_dir,
            workers=n_workers,
            query_block_frames=query_block_frames,
            run_kernel_self_test=False,
        )
        accel_equiv_sec = _time.perf_counter() - t_acc0
        g2_equiv = compare_closures_bit_exact(ref_closure, acc_closure)
        g2_equiv["n_clips"] = len(eq_sub["clips"])
        g2_equiv["n_frames"] = eq_frames
        g2_equiv["cpu_ref_wall_sec"] = round(cpu_equiv_sec, 4)
        g2_equiv["accel_wall_sec"] = round(accel_equiv_sec, 4)
        g2_equiv["measured_speedup_on_equiv_subset"] = round(cpu_equiv_sec / max(1e-6, accel_equiv_sec), 3)

        # G_ACCEL_4: Deterministic crash-resume equivalence check on subset
        cr_n = min(500, len(eq_sub["clips"]))
        cr_sub = _slice_s4_corpus_subset(eq_sub, list(range(cr_n)))
        cr_unint = run_accelerated_exact_pdq_isolation(
            cr_sub["clips"],
            orig_hashes=cr_sub["orig_hashes"],
            mirror_hashes=cr_sub["mirror_hashes"],
            pts=cr_sub["pts"],
            clip_offsets=cr_sub["clip_offsets"],
            store_db_path=od / "crash_uninterrupted.sqlite",
            include_narrow_donor_index=True,
            isolation_protocol=proto,
            crop90_orig_hashes=cr_sub["crop90_orig_hashes"],
            crop90_mirror_hashes=cr_sub["crop90_mirror_hashes"],
            device=device,
            allow_cuda_ext=allow_cuda_ext,
            cuda_build_dir=cuda_build_dir,
            workers=1,
            query_block_frames=max(64, int(cr_sub["orig_hashes"].shape[0]) // 2 + 1),
            run_kernel_self_test=False,
        )
        cr_db = od / "crash_resumed.sqlite"
        cr_part = run_accelerated_exact_pdq_isolation(
            cr_sub["clips"],
            orig_hashes=cr_sub["orig_hashes"],
            mirror_hashes=cr_sub["mirror_hashes"],
            pts=cr_sub["pts"],
            clip_offsets=cr_sub["clip_offsets"],
            store_db_path=cr_db,
            include_narrow_donor_index=True,
            isolation_protocol=proto,
            crop90_orig_hashes=cr_sub["crop90_orig_hashes"],
            crop90_mirror_hashes=cr_sub["crop90_mirror_hashes"],
            device=device,
            allow_cuda_ext=allow_cuda_ext,
            cuda_build_dir=cuda_build_dir,
            workers=1,
            query_block_frames=max(64, int(cr_sub["orig_hashes"].shape[0]) // 2 + 1),
            interrupt_after_units_for_test=4,
            run_kernel_self_test=False,
        )
        cr_resumed = run_accelerated_exact_pdq_isolation(
            cr_sub["clips"],
            orig_hashes=cr_sub["orig_hashes"],
            mirror_hashes=cr_sub["mirror_hashes"],
            pts=cr_sub["pts"],
            clip_offsets=cr_sub["clip_offsets"],
            store_db_path=cr_db,
            include_narrow_donor_index=True,
            isolation_protocol=proto,
            crop90_orig_hashes=cr_sub["crop90_orig_hashes"],
            crop90_mirror_hashes=cr_sub["crop90_mirror_hashes"],
            device=device,
            allow_cuda_ext=allow_cuda_ext,
            cuda_build_dir=cuda_build_dir,
            workers=1,
            query_block_frames=max(64, int(cr_sub["orig_hashes"].shape[0]) // 2 + 1),
            run_kernel_self_test=False,
        )
        g4_crash = compare_closures_bit_exact(cr_unint, cr_resumed)
        g4_crash["partial_exhausted_was_false"] = (cr_part["closure_exhausted"] is False)
        g4_crash["resumed_exhausted_was_true"] = (cr_resumed["closure_exhausted"] is True)
        g4_crash["units_skipped_on_resume"] = int(cr_resumed["capacity_model"]["checkpoint_stats"]["units_skipped_resumed"])
        g4_passed = bool(
            g4_crash["bit_exact_match"]
            and g4_crash["partial_exhausted_was_false"]
            and g4_crash["resumed_exhausted_was_true"]
            and g4_crash["units_skipped_on_resume"] >= 4
        )

        # G_ACCEL_3: Multi-scale real-media scaling & resource benchmark
        scale_rows: list[dict[str, Any]] = []
        max_vram_seen = 0.0
        max_rss_seen = 0.0
        for raw_sz in sorted({int(x) for x in scale_sizes if int(x) > 0}):
            sc_idx = _select_stratified_s4_indices(corpus["clips"], raw_sz)
            if not sc_idx:
                continue
            sc_sub = _slice_s4_corpus_subset(corpus, sc_idx)
            sc_n = len(sc_sub["clips"])
            sc_f = int(sc_sub["orig_hashes"].shape[0])
            sc_res = run_accelerated_exact_pdq_isolation(
                sc_sub["clips"],
                orig_hashes=sc_sub["orig_hashes"],
                mirror_hashes=sc_sub["mirror_hashes"],
                pts=sc_sub["pts"],
                clip_offsets=sc_sub["clip_offsets"],
                store_db_path=od / f"scale_{sc_n}.sqlite",
                live_progress_path=od / f"scale_{sc_n}_live_progress.json",
                include_narrow_donor_index=True,
                isolation_protocol=proto,
                crop90_orig_hashes=sc_sub["crop90_orig_hashes"],
                crop90_mirror_hashes=sc_sub["crop90_mirror_hashes"],
                device=device,
                allow_cuda_ext=allow_cuda_ext,
                cuda_build_dir=cuda_build_dir,
                workers=n_workers,
                query_block_frames=query_block_frames,
                run_kernel_self_test=False,
            )
            cm = sc_res["capacity_model"]
            vram_g = float(cm.get("peak_gpu_vram_gib") or 0.0)
            rss_g = float(cm.get("peak_rss_bytes_observed") or 0.0) / (1024.0**3)
            max_vram_seen = max(max_vram_seen, vram_g)
            max_rss_seen = max(max_rss_seen, rss_g)
            scale_rows.append(
                {
                    "requested_clips": raw_sz,
                    "actual_clips": sc_n,
                    "actual_frames": sc_f,
                    "total_wall_sec": cm["total_wall_sec"],
                    "stage_seconds": cm["stage_seconds"],
                    "peak_gpu_vram_gib": cm["peak_gpu_vram_gib"],
                    "peak_host_rss_gib": round(rss_g, 4),
                    "sqlite_disk_mib": round(float(cm["sqlite_store_disk_bytes"]) / (1024.0**2), 3),
                    "hot_bucket_telemetry": cm["hot_bucket_telemetry"],
                    "ub_screen_stats": cm["ub_screen_stats"],
                    "verified_pair_counts": sc_res["verified_pair_counts"],
                    "closure_rounds": sc_res["closure_rounds"],
                }
            )
            del sc_sub, sc_res
            gc.collect()

        # Empirical full-corpus projection from largest measured scale (strictly decomposing O(F) vs O(F^2)!)
        projection: dict[str, Any] = {"basis": "no_scale_rows"}
        if scale_rows and total_corpus_frames > 0:
            largest = scale_rows[-1]
            f_meas = max(1, int(largest["actual_frames"]))
            ratio = float(total_corpus_frames) / float(f_meas)
            st = largest["stage_seconds"]
            # Linear O(F) components: upload, exact equijoins, index_build, O(1) direct empty-bucket probes
            # Quadratic O(F^2) components: non-empty bucket collisions -> dedup, stage_a_ub, stage_b_dp, sqlite_commit
            t_lin = float(st.get("upload_pack_sec", 0.0) + st.get("index_build_sec", 0.0) + st.get("exact_equijoins_sec", 0.0))
            t_probe = float(st.get("mih_probe_sec", 0.0))
            t_ver = float(st.get("dedup_sec", 0.0) + st.get("stage_a_ub_sec", 0.0) + st.get("stage_b_dp_sec", 0.0) + st.get("sqlite_commit_sec", 0.0))
            # Lower bound: probe scales O(F); Conservative upper bound: probe scales O(F^2) (all buckets grow linearly with F)
            est_low_sec = (t_lin + t_probe) * ratio + t_ver * (ratio**2)
            est_high_sec = t_lin * ratio + (t_probe + t_ver) * (ratio**2)
            projection = {
                "measured_largest_scale_clips": largest["actual_clips"],
                "measured_largest_scale_frames": f_meas,
                "full_corpus_clips": total_corpus_clips,
                "full_corpus_frames": total_corpus_frames,
                "frame_scale_ratio": round(ratio, 3),
                "projected_full_corpus_hours_lower_bound_linear_probe": round(est_low_sec / 3600.0, 4),
                "projected_full_corpus_hours_conservative_upper_quadratic_probe": round(est_high_sec / 3600.0, 4),
                "note": (
                    "Empirical two-regime scaling envelope from measured real-media stage timings "
                    "(lower bound assumes O(F) sparse bucket probing + O(F^2) verification; "
                    "conservative upper bound assumes O(F^2) bucket growth + O(F^2) verification)."
                ),
            }

        g3_resource_ok = (max_vram_seen <= float(max_vram_gib_gate)) and (max_rss_seen <= float(max_rss_gib_gate))
        all_passed = bool(g1_self_test.get("passed") and g2_equiv.get("bit_exact_match") and g3_resource_ok and g4_passed)
        failed_gates = []
        if not g1_self_test.get("passed"):
            failed_gates.append("G_ACCEL_1_KERNEL_SELF_TEST")
        if not g2_equiv.get("bit_exact_match"):
            failed_gates.append("G_ACCEL_2_REAL_MEDIA_BIT_EXACT_EQUIVALENCE")
        if not g3_resource_ok:
            failed_gates.append(f"G_ACCEL_3_RESOURCE_LIMIT:vram={max_vram_seen:.2f}GiB,rss={max_rss_seen:.2f}GiB")
        if not g4_passed:
            failed_gates.append("G_ACCEL_4_CRASH_RESUME_EQUIVALENCE")

        report = _seal_receipt(
            {
                "schema_version": "uarcap_v42_s4_accel_benchmark_acceptance_v1",
                "generated_at_utc": utc_now_iso(),
                "status": "S4_ACCEL_ACCEPTANCE_PASS" if all_passed else "S4_ACCEL_ACCEPTANCE_FAIL",
                "all_gates_passed": all_passed,
                "failed_gates": failed_gates,
                "isolation_protocol": proto,
                "backend_name": runtime.backend_name,
                "device": runtime.device,
                "gpu_used": bool(runtime.gpu_used),
                "gpu_name": runtime.gpu_name,
                "gpu_total_vram_gib": runtime.gpu_total_vram_gib,
                "cuda_ext_fallback_reason": runtime.cuda_ext_fallback_reason,
                "torch_version": runtime.torch_version,
                "workers": n_workers,
                "outside_4h_pilot_clock": True,
                "code_version": CODE_VERSION_TAG,
                "work_dir": str(wd.resolve()),
                "out_dir": str(od.resolve()),
                "frozen_protocol_sha256": proto_ok["decision_sha256"],
                "isolation_addendum_v2_1_sha256": proto_ok.get("addendum_v2_1_sha256"),
                "backend_acceleration_addendum_sha256": accel_add_sha,
                "shard_dir": str(sd.resolve()),
                "shard_load_sec": round(load_sec, 4),
                "total_corpus_clips": total_corpus_clips,
                "total_corpus_frames": total_corpus_frames,
                "legacy_store_readonly_snapshot": legacy_ro_snapshot,
                "G_ACCEL_1_kernel_self_test": g1_self_test,
                "G_ACCEL_2_real_media_equivalence": g2_equiv,
                "G_ACCEL_3_multiscale_benchmark": {
                    "resource_gates_passed": g3_resource_ok,
                    "max_vram_gib_observed": round(max_vram_seen, 4),
                    "max_rss_gib_observed": round(max_rss_seen, 4),
                    "scale_runs": scale_rows,
                    "empirical_full_corpus_projection": projection,
                },
                "G_ACCEL_4_crash_resume_equivalence": {
                    "passed": g4_passed,
                    **g4_crash,
                },
            }
        )
        atomic_write_json(od / "S4_ACCEL_BENCHMARK_ACCEPTANCE_REPORT.json", report)
        return report


def op_run_pdq_isolation_accel(
    *,
    work_dir: str | Path,
    media_manifest_json: str | Path,
    shard_dir: str | Path | None = None,
    legacy_store_db_path: str | Path | None = None,
    target_small: int = 100_000,
    target_large: int = 500_000,
    msvd_manifest_json: str | Path | None = None,
    require_validation_pass: bool = True,
    allow_unit_test_scale: bool = False,
    authorize_gpu_isolation_accel: bool = False,
    benchmark_acceptance_receipt_json: str | Path | None = None,
    device: str = "auto",
    allow_cuda_ext: bool = True,
    cuda_build_dir: str | Path | None = None,
    workers: int = 8,
    auto_workers_from_receipt: bool = False,
    query_block_frames: int = 1_000_000,
    max_wall_seconds: float | None = None,
    brute_force_sample_size: int = 64,
    isolation_protocol: str = "v2_1_pdqx",
    gpu_lock_path: str | Path = DEFAULT_SHARED_GPU_LOCK_PATH,
    promote_to_primary_receipt: bool = True,
) -> dict[str, Any]:
    """Gated production execution of the GPU/CPU exact accelerated S4 isolation & transitive closure.

    - Explicitly verifies raw bytes of both frozen `v2_1_pdqx` protocol and `s4_exact_backend_acceleration` addendum.
    - Requires `--authorize-gpu-isolation-accel` whenever executing on GPU in production mode.
    - Acquires `SharedGPULockGuard` when `gpu_used=True` and explicitly records `gpu_used=True` in the sealed receipt.
    - NEVER modifies legacy S4 SQLite (`pdq_isolation_store_v2_1_pdqx.sqlite`) or legacy budget ledger;
      writes to separate `pdq_isolation_store_v2_1_pdqx_accel.sqlite` and `cpu_budget_closure_accel_ledger.json`
      while inheriting prior ledgers read-only and cross-auditing 100% rediscovery of legacy `pending_candidates`.
    """
    from .cpu_budget import PersistentCPUBudget
    from .media_near_dup_index import (
        build_42a_closure_chain,
        build_aux_crop90_mih_index_for_protocol,
        build_narrow_mih_index_for_protocol,
        build_wide_mih_index_for_protocol,
        verify_mih_recall_against_brute_force,
    )
    from .media_pdq_fingerprint import (
        ISOLATION_PROTOCOL_V2,
        ISOLATION_PROTOCOL_V2_1,
        get_media_toolchain_versions,
        get_toolchain_digest_for_protocol,
        protocol_has_crop90_view,
        validate_isolation_protocol,
    )
    from .protocol import load_s4_accel_addendum, verify_frozen_protocols_raw_bytes
    from .s4_accel_closure import run_accelerated_exact_pdq_isolation
    from .s4_gpu_kernels import select_s4_kernel_backend

    proto = validate_isolation_protocol(isolation_protocol)
    has_c90 = protocol_has_crop90_view(proto)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    n_workers = _resolve_workers_option(wd, workers, auto_workers_from_receipt)

    proto_ok = verify_frozen_protocols_raw_bytes(
        require_v2=(proto in (ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1)),
        require_v2_1=(proto == ISOLATION_PROTOCOL_V2_1),
    )
    _, accel_add_sha = load_s4_accel_addendum()

    runtime_probe = select_s4_kernel_backend(
        device=device,
        allow_cuda_ext=allow_cuda_ext,
        cuda_build_dir=cuda_build_dir,
    )
    production_mode = not bool(allow_unit_test_scale)
    if production_mode:
        if runtime_probe.gpu_used and not bool(authorize_gpu_isolation_accel):
            raise GateBlockedError(
                "GPU_ISOLATION_ACCEL_NOT_AUTHORIZED: GPU-accelerated S4 requires explicit "
                "--authorize-gpu-isolation-accel flag after benchmark acceptance passes."
            )
        if not require_validation_pass:
            raise GateBlockedError("PRODUCTION_GATE_VIOLATION: cannot skip automatic scientific validation in production mode.")
        if int(target_small) != 100_000 or int(target_large) != 500_000:
            raise GateBlockedError(
                f"PRODUCTION_GATE_VIOLATION: shrunk chain targets ({target_small}, {target_large}) forbidden in production mode."
            )

    # Optional cryptographic check of benchmark acceptance receipt before running production accelerated S4
    bench_acc_sha: str | None = None
    if benchmark_acceptance_receipt_json is not None:
        bp = Path(benchmark_acceptance_receipt_json)
        if not bp.exists():
            raise GateBlockedError(f"BENCHMARK_ACCEPTANCE_MISSING: {bp}")
        brec = read_json(bp)
        rec_sha = brec.get("receipt_sha256")
        body = {k: v for k, v in brec.items() if k != "receipt_sha256"}
        if not rec_sha or sha256_json(body) != rec_sha:
            raise GateBlockedError("BENCHMARK_ACCEPTANCE_TAMPERED: receipt_sha256 mismatch")
        if brec.get("status") != "S4_ACCEL_ACCEPTANCE_PASS" or not bool(brec.get("all_gates_passed")):
            raise GateBlockedError(f"BENCHMARK_ACCEPTANCE_NOT_PASSED: status={brec.get('status')!r}")
        if brec.get("backend_acceleration_addendum_sha256") != accel_add_sha:
            raise GateBlockedError("BENCHMARK_ACCEPTANCE_ADDENDUM_MISMATCH")
        bench_acc_sha = str(rec_sha)

    manifest_sha = sha256_file(media_manifest_json)
    paths = _protocol_work_paths(wd, proto)
    blockers: list[str] = []

    expected_val_tc = get_toolchain_digest_for_protocol(
        get_media_toolchain_versions(isolation_protocol=proto),
        isolation_protocol=proto,
    )
    val_chk = _verify_validation_gate_receipt(
        wd,
        manifest_sha,
        require_full_protocol_scale=production_mode,
        expected_toolchain_digest=expected_val_tc,
        expected_isolation_protocol=proto,
    )
    val_passed = bool(val_chk["verified"])
    val_full_scale = bool(val_chk["full_protocol_scale"])
    val_violations = list(val_chk["violations"])
    if require_validation_pass and not val_passed:
        blockers.append(f"AUTOMATIC_SCIENTIFIC_VALIDATION_NOT_PASSED:{val_violations}")

    msvd_manifest_verified = False
    msvd_manifest_sha = None
    if msvd_manifest_json is not None:
        mp = Path(msvd_manifest_json)
        if not mp.exists():
            blockers.append(f"MSVD_MANIFEST_NOT_FOUND:{mp}")
        else:
            msvd_manifest_sha = sha256_file(mp)
            msvd_recs = _normalize_media_manifest_records(read_json(mp))
            msvd_ids = {str(r["clip_id"]) for r in msvd_recs if r.get("clip_id")}
            if not msvd_ids:
                blockers.append("MSVD_MANIFEST_EMPTY")
            else:
                msvd_manifest_verified = True

    sd = Path(shard_dir) if shard_dir else (paths["campaign_dir"] / "shards")
    corpus = _load_and_merge_shards_for_s4(
        media_manifest_json=media_manifest_json,
        shard_dir=sd,
        isolation_protocol=proto,
    )
    merged_clips = corpus["clips"]
    all_orig = corpus["orig_hashes"]
    all_mir = corpus["mirror_hashes"]
    all_c90_orig = corpus["crop90_orig_hashes"]
    all_c90_mir = corpus["crop90_mirror_hashes"]
    all_pts = corpus["pts"]
    clip_offsets = corpus["clip_offsets"]

    # Non-empty brute-force MIH recall self-audit across ALL active MIH geometries
    n_fr_total = int(all_orig.shape[0])
    bf_n = min(int(brute_force_sample_size), n_fr_total)
    bf_aux: dict[str, Any] | None = None
    if bf_n > 0:
        sample_fids = np.linspace(0, n_fr_total - 1, bf_n, dtype=np.int64)
        sample_db_n = min(2048, n_fr_total)
        sample_db_fids = np.linspace(0, n_fr_total - 1, sample_db_n, dtype=np.int64)
        sample_db = all_orig[sample_db_fids]
        sample_f2c = np.arange(sample_db_n, dtype=np.int32)
        bf_wide = verify_mih_recall_against_brute_force(
            build_wide_mih_index_for_protocol(sample_db, sample_f2c, isolation_protocol=proto),
            all_orig[sample_fids],
        )
        bf_narrow = verify_mih_recall_against_brute_force(
            build_narrow_mih_index_for_protocol(sample_db, sample_f2c, isolation_protocol=proto),
            all_orig[sample_fids],
        )
        if has_c90 and all_c90_orig is not None:
            bf_aux = verify_mih_recall_against_brute_force(
                build_aux_crop90_mih_index_for_protocol(
                    all_c90_orig[sample_db_fids], sample_f2c, isolation_protocol=proto
                ),
                all_orig[sample_fids],
            )
    else:
        bf_wide = {"passed_100pct_recall": False, "recall": 0.0, "n_queries": 0}
        bf_narrow = {"passed_100pct_recall": False, "recall": 0.0, "n_queries": 0}
        if has_c90:
            bf_aux = {"passed_100pct_recall": False, "recall": 0.0, "n_queries": 0}
        blockers.append("EMPTY_BRUTE_FORCE_RECALL_AUDIT:zero_indexed_frames")

    campaign_dir = paths["campaign_dir"]
    legacy_db = Path(legacy_store_db_path) if legacy_store_db_path else paths["closure_db"]
    accel_db = wd / f"{paths['closure_db'].stem}_accel.sqlite"
    live_progress_file = campaign_dir / "S4_ACCEL_LIVE_PROGRESS.json"

    # Separate accelerated ledger inheriting ALL prior ledgers (including untouched legacy S4 closure ledger!)
    prior_ledgers = [
        campaign_dir / "cpu_budget_benchmark_ledger.json",
        campaign_dir / "cpu_budget_extract_ledger.json",
        campaign_dir / "cpu_budget_closure_ledger.json",
        campaign_dir / "cpu_budget_ledger.json",
    ]
    if proto in (ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1):
        prior_ledgers.append(paths["v1_benchmark_ledger"])
    if proto == ISOLATION_PROTOCOL_V2_1:
        prior_ledgers.append(paths["v2_benchmark_ledger"])
    budget = PersistentCPUBudget(
        campaign_dir / "cpu_budget_closure_accel_ledger.json",
        max_wall_seconds=max_wall_seconds,
        phase="pdq_closure_exact_accel",
        prior_ledger_paths=prior_ledgers,
    )

    lock_cm = SharedGPULockGuard(gpu_lock_path) if runtime_probe.gpu_used else contextlib.nullcontext()
    with lock_cm:
        closure = run_accelerated_exact_pdq_isolation(
            merged_clips,
            orig_hashes=all_orig,
            mirror_hashes=all_mir,
            pts=all_pts,
            clip_offsets=clip_offsets,
            store_db_path=accel_db,
            live_progress_path=live_progress_file,
            legacy_store_db_path=legacy_db if legacy_db.exists() else None,
            include_narrow_donor_index=True,
            msvd_manifest_verified=msvd_manifest_verified,
            isolation_protocol=proto,
            crop90_orig_hashes=all_c90_orig,
            crop90_mirror_hashes=all_c90_mir,
            device=device,
            allow_cuda_ext=allow_cuda_ext,
            cuda_build_dir=cuda_build_dir,
            workers=n_workers,
            query_block_frames=query_block_frames,
            cpu_budget=budget,
        )

    budget_snap = budget.snapshot()
    chain_feas = build_42a_closure_chain(
        closure,
        target_small=target_small,
        target_large=target_large,
    )

    if closure["counts"]["anchor_fp_pass_rate"] < 1.0:
        blockers.append(
            f"PROTECTED_ANCHOR_FP_PASS_RATE_BELOW_100PCT:{closure['counts']['anchor_fp_ok']}/{closure['counts']['anchor_total']}"
        )
    mih_all_ok = bool(
        bf_wide["passed_100pct_recall"]
        and bf_narrow["passed_100pct_recall"]
        and (bf_aux is None or bf_aux["passed_100pct_recall"])
    )
    if not mih_all_ok:
        blockers.append("MIH_BRUTE_FORCE_RECALL_BELOW_100PCT")
    if not closure["closure_exhausted"]:
        blockers.append("CLOSURE_NOT_EXHAUSTED")
    if not chain_feas["feasible"]:
        blockers.append(
            f"42A_CHAIN_INFEASIBLE:eligible_dedup_clips={chain_feas['total_eligible_dedup_clips']}<target_large={target_large}"
        )
    leg_aud = closure.get("legacy_store_audit")
    if isinstance(leg_aud, Mapping):
        sub_aud = leg_aud.get("pending_subset_cross_audit")
        if isinstance(sub_aud, Mapping) and not bool(sub_aud.get("passed_100pct_subset_rediscovery", True)):
            blockers.append(f"LEGACY_PENDING_SUBSET_CROSS_AUDIT_FAILED:missing={sub_aud.get('missing_in_accel')}")

    status = STATUS_ISOLATION_VERIFIED if not blockers else STATUS_DATA_ISOLATION_BLOCKED
    artifacts_dir = wd / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    full_path = artifacts_dir / "pdq_isolation_closure_full.json"
    bf_audit_payload: dict[str, Any] = {"wide": bf_wide, "narrow": bf_narrow}
    if bf_aux is not None:
        bf_audit_payload["aux_crop90"] = bf_aux
    full_payload = {
        "isolation_protocol": proto,
        "backend_name": closure["backend_name"],
        "gpu_used": bool(closure["gpu_used"]),
        "backend_acceleration_addendum_sha256": accel_add_sha,
        "closure": closure,
        "chain_feasibility": chain_feas,
        "mih_brute_force_audit": bf_audit_payload,
    }
    atomic_write_json(full_path, full_payload)

    receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_pdq_isolation_receipt_v4_exact_accel",
            "isolation_protocol": proto,
            "generated_at_utc": utc_now_iso(),
            "status": status,
            "backend_name": closure["backend_name"],
            "device": closure["device"],
            "workers": n_workers,
            "auto_workers_from_receipt": bool(auto_workers_from_receipt),
            "query_block_frames": int(query_block_frames),
            "execution_scope": "production" if production_mode else "fixture_test_only",
            "production_eligible": bool(production_mode and status == STATUS_ISOLATION_VERIFIED),
            "gpu_isolation_accel_authorized": bool(authorize_gpu_isolation_accel),
            "benchmark_acceptance_receipt_sha256": bench_acc_sha,
            "blockers": blockers,
            "validation_passed": val_passed,
            "validation_full_protocol_scale": val_full_scale,
            "validation_violations": val_violations,
            "msvd_manifest_verified": bool(msvd_manifest_verified),
            "msvd_manifest_sha256": msvd_manifest_sha,
            "outside_4h_pilot_clock": True,
            "gpu_used": bool(closure["gpu_used"]),
            "v3_touched": False,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": proto_ok["decision_sha256"],
            "isolation_addendum_sha256": proto_ok["addendum_sha256"],
            "isolation_addendum_v2_sha256": proto_ok.get("addendum_v2_sha256"),
            "isolation_addendum_v2_1_sha256": proto_ok.get("addendum_v2_1_sha256"),
            "backend_acceleration_addendum_sha256": accel_add_sha,
            "media_manifest_sha256": manifest_sha,
            "shard_dir": str(sd.resolve()),
            "accel_store_db_path": str(accel_db.resolve()),
            "live_progress_path": str(live_progress_file.resolve()),
            "budget_ledger_path": str((campaign_dir / "cpu_budget_closure_accel_ledger.json").resolve()),
            "budget_snapshot": budget_snap,
            "legacy_store_audit": closure.get("legacy_store_audit"),
            "kernel_self_test": closure.get("kernel_self_test"),
            "counts": closure["counts"],
            "capacity_model": closure.get("capacity_model"),
            "mih_100pct_recall_verified": mih_all_ok,
            "chain_feasible": bool(chain_feas["feasible"]),
            "chain_strict_nesting_verified": bool(chain_feas["strict_nesting_verified"]),
            "full_closure_path": str(full_path.resolve()),
            "full_closure_sha256": sha256_file(full_path),
        }
    )
    atomic_write_json(_receipt_path(wd, f"receipt_pdq_isolation_{proto}_accel.json"), receipt)
    if promote_to_primary_receipt:
        cur_p = _receipt_path(wd, "receipt_pdq_isolation.json")
        arch_p = _receipt_path(wd, "receipt_pdq_isolation_legacy_cpu_archive.json")
        if cur_p.exists() and not arch_p.exists():
            try:
                old_obj = read_json(cur_p)
                if not bool(old_obj.get("gpu_used", False)):
                    shutil.copy2(cur_p, arch_p)
            except Exception:
                pass
        if proto == ISOLATION_PROTOCOL_V2_1:
            atomic_write_json(_receipt_path(wd, "receipt_pdq_isolation_v2_1_pdqx.json"), receipt)
        elif proto == ISOLATION_PROTOCOL_V2:
            atomic_write_json(_receipt_path(wd, "receipt_pdq_isolation_v2_pdqx.json"), receipt)
        atomic_write_json(cur_p, receipt)
    return receipt
