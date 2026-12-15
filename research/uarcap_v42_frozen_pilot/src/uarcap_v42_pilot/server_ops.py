"""Stage 7: Gated Server Execution Operations (Zero V3 Interference, Strict Authorization & Gate Enforcement).

Provides the 7 independent operational entrypoints:
1. `inspect_assets`       (CPU read-only)
2. `prepare_isolation`    (CPU read-only / local media fingerprint audit -> ISOLATION_VERIFIED | DATA_ISOLATION_BLOCKED)
3. `build_cohort_chain`   (CPU, strictly gated on ISOLATION_VERIFIED)
4. `validate_assets`      (CPU, strictly gated on protocol SHA + ISOLATION_VERIFIED + cohort/chain + FROZEN_VERIFIED generator config)
5. `gpu_acceptance`       (GPU, strictly gated on validate_assets PASS + explicit authorization)
6. `run_frozen_pilot`     (GPU, strictly gated on validate_assets PASS + GPU_ACCEPTANCE_PASS + explicit authorization)
7. `collect_results`      (CPU read-only result & SHA256SUMS collector)

Safety invariants:
- NEVER touches old V3 Worker, DAG, Watchdog, existing caches, or systemd units.
- NEVER acquires shared GPU lock without explicit authorization flag (`--authorize-gpu-acceptance` / `--authorize-frozen-pilot`).
- NEVER modifies production X-CLIP or EVCap source files.
- NEVER runs formal 32-source training (out of scope for V4.2 pilot).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from .atomic_io import atomic_write_json, read_json, sha256_file, sha256_json, utc_now_iso
from .data_isolation import STATUS_DATA_ISOLATION_BLOCKED, STATUS_ISOLATION_VERIFIED
from .generator_interface import ORIGINAL_PRODUCTION_PROMPT_SHA256
from .protocol import (
    FROZEN_DECISION_SHA256,
    default_generator_freeze_candidate_path,
    default_server_paths_config,
    load_frozen_protocol,
)


class GateBlockedError(RuntimeError):
    """Raised when a mandatory prerequisite gate is missing, failed, or unauthorized."""


def _receipt_path(work_dir: Path, name: str) -> Path:
    return work_dir / "receipts" / name


def _require_receipt_status(work_dir: Path, filename: str, expected_status: str, gate_label: str) -> dict[str, Any]:
    rp = _receipt_path(work_dir, filename)
    if not rp.exists():
        raise GateBlockedError(f"GATE_BLOCKED ({gate_label}): required receipt missing: {rp}")
    rec = read_json(rp)
    actual = rec.get("status")
    if actual != expected_status:
        raise GateBlockedError(
            f"GATE_BLOCKED ({gate_label}): expected {filename} status={expected_status!r}, got {actual!r} "
            f"(blockers={rec.get('blockers', [])})"
        )
    return rec


def op_inspect_assets(
    *,
    work_dir: str | Path,
    server_paths_json: str | Path | None = None,
    hash_large_files: bool = False,
) -> dict[str, Any]:
    """Read-only CPU asset inspection against `server_asset_paths_from_handoff.json`.

    Verifies frozen protocol SHA, checks existence & SHA256 of X-CLIP/EVCap/prompt/search.py/features
    without touching GPU or V3.
    """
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

    status = "ASSETS_PRESENT_STATIC" if (not missing_paths and not sha_mismatches) else "ASSETS_MISSING_OR_MISMATCH"
    receipt = {
        "schema_version": "uarcap_v42_inspect_assets_receipt_v1",
        "generated_at_utc": utc_now_iso(),
        "status": status,
        "frozen_protocol_sha256": binding.decision_sha256,
        "server_paths_config": str(cfg_path),
        "n_checked": len(checks),
        "n_missing": len(missing_paths),
        "n_sha_mismatches": len(sha_mismatches),
        "missing_paths": missing_paths,
        "sha_mismatches": sha_mismatches,
        "checks": checks,
        "gpu_used": False,
        "v3_touched": False,
    }
    atomic_write_json(_receipt_path(wd, "receipt_inspect_assets.json"), receipt)
    return receipt


def op_validate_assets(
    *,
    work_dir: str | Path,
    generator_freeze_json: str | Path | None = None,
) -> dict[str, Any]:
    """Strict CPU pre-GPU validation gate.

    Verifies ALL 4 mandatory CPU prerequisites before GPU acceptance is permitted:
    1. Frozen `FROZEN_PILOT_DECISION.json` SHA256 == `0b76d934...`.
    2. `receipt_isolation_audit.json` status == `ISOLATION_VERIFIED` (blocks if `DATA_ISOLATION_BLOCKED`).
    3. `receipt_cohort_chain.json` status == `COHORT_CHAIN_FROZEN` with `nesting_verified=True`.
    4. `generator_freeze.json` status == `FROZEN_VERIFIED` (blocks if `CONFIG_FREEZE_REQUIRED`).
    """
    wd = Path(work_dir)
    blockers: list[str] = []

    binding = load_frozen_protocol()
    if binding.decision_sha256 != FROZEN_DECISION_SHA256:
        blockers.append("FROZEN_PROTOCOL_SHA_MISMATCH")

    iso_path = _receipt_path(wd, "receipt_isolation_audit.json")
    if not iso_path.exists():
        blockers.append(f"MISSING_ISOLATION_RECEIPT:{iso_path}")
    else:
        iso = read_json(iso_path)
        if iso.get("status") != STATUS_ISOLATION_VERIFIED:
            blockers.append(f"{STATUS_DATA_ISOLATION_BLOCKED}: {iso.get('blockers', [])}")

    cc_path = _receipt_path(wd, "receipt_cohort_chain.json")
    if not cc_path.exists():
        blockers.append(f"MISSING_COHORT_CHAIN_RECEIPT:{cc_path}")
    else:
        cc = read_json(cc_path)
        if cc.get("status") != "COHORT_CHAIN_FROZEN" or not cc.get("nesting_verified", False):
            blockers.append(f"COHORT_CHAIN_INVALID:{cc.get('status')}")

    gf_path = Path(generator_freeze_json) if generator_freeze_json else default_generator_freeze_candidate_path()
    if not gf_path.exists():
        blockers.append(f"CONFIG_FREEZE_REQUIRED: missing {gf_path}")
    else:
        gf = read_json(gf_path)
        if gf.get("freeze_status") != "FROZEN_VERIFIED":
            blockers.append(
                f"CONFIG_FREEZE_REQUIRED: generator freeze status is {gf.get('freeze_status')!r} "
                f"(must verify server search.py SHA256, decode_reserve_tokens, and prompt_file SHA256={ORIGINAL_PRODUCTION_PROMPT_SHA256})"
            )

    status = "PASS" if not blockers else "BLOCKED"
    receipt = {
        "schema_version": "uarcap_v42_validate_assets_receipt_v1",
        "generated_at_utc": utc_now_iso(),
        "status": status,
        "blockers": blockers,
        "frozen_protocol_sha256": binding.decision_sha256,
        "gpu_used": False,
        "v3_touched": False,
    }
    atomic_write_json(_receipt_path(wd, "receipt_validate_assets.json"), receipt)
    return receipt


def check_gpu_acceptance_gate(
    *,
    work_dir: str | Path,
    authorized: bool,
) -> dict[str, Any]:
    """Enforce mandatory CPU prerequisites + explicit human authorization before GPU acceptance."""
    if not authorized:
        raise GateBlockedError(
            "GATE_BLOCKED (GPU_ACCEPTANCE): explicit --authorize-gpu-acceptance flag required. "
            "Never acquire shared GPU lock or touch GPU without independent authorization."
        )
    wd = Path(work_dir)
    _require_receipt_status(wd, "receipt_isolation_audit.json", STATUS_ISOLATION_VERIFIED, "ISOLATION")
    _require_receipt_status(wd, "receipt_validate_assets.json", "PASS", "VALIDATE_ASSETS")
    return {"gate_open": True, "stage": "gpu-acceptance"}


def check_frozen_pilot_gate(
    *,
    work_dir: str | Path,
    authorized: bool,
) -> dict[str, Any]:
    """Enforce ALL 4 mandatory gates before formal 128-source frozen pilot may start."""
    if not authorized:
        raise GateBlockedError(
            "GATE_BLOCKED (RUN_FROZEN_PILOT): explicit --authorize-frozen-pilot flag required "
            "(FROZEN_PILOT_DECISION.json has execution_authorized=false until independent sign-off)."
        )
    wd = Path(work_dir)
    _require_receipt_status(wd, "receipt_isolation_audit.json", STATUS_ISOLATION_VERIFIED, "ISOLATION")
    _require_receipt_status(wd, "receipt_cohort_chain.json", "COHORT_CHAIN_FROZEN", "COHORT_CHAIN")
    _require_receipt_status(wd, "receipt_validate_assets.json", "PASS", "VALIDATE_ASSETS")
    _require_receipt_status(wd, "receipt_gpu_acceptance.json", "GPU_ACCEPTANCE_PASS", "GPU_ACCEPTANCE")
    return {"gate_open": True, "stage": "run-frozen-pilot"}


def op_collect_results(
    *,
    work_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Collect read-only receipts and pilot summaries into an isolated delivery directory with SHA256SUMS."""
    wd = Path(work_dir)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []
    sha_lines: list[str] = []

    candidates = [
        wd / "receipts" / "receipt_inspect_assets.json",
        wd / "receipts" / "receipt_isolation_audit.json",
        wd / "receipts" / "receipt_cohort_chain.json",
        wd / "receipts" / "receipt_validate_assets.json",
        wd / "receipts" / "receipt_gpu_acceptance.json",
        wd / "pilot_out" / "PILOT_DECISION_SUMMARY.json",
    ]
    for src in candidates:
        if src.exists() and src.is_file():
            dst = od / src.name
            data = src.read_bytes()
            dst.write_bytes(data)
            h = sha256_file(dst)
            collected.append({"file": src.name, "sha256": h, "size_bytes": len(data)})
            sha_lines.append(f"{h}  {src.name}")

    (od / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + ("\n" if sha_lines else ""), encoding="utf-8", newline="\n")
    manifest = {
        "schema_version": "uarcap_v42_collected_results_v1",
        "generated_at_utc": utc_now_iso(),
        "work_dir": str(wd),
        "delivery_dir": str(od),
        "collected_files": collected,
        "manifest_sha256": sha256_json(collected),
    }
    atomic_write_json(od / "COLLECTION_MANIFEST.json", manifest)
    return manifest
