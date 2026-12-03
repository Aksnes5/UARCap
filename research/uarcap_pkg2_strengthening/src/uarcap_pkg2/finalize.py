"""Independent-of-LLM automatic completion, strict output validation, fault-isolated analysis & delivery.

Runs automatically after the formal queue finishes (including on PARTIAL_WITH_FAILURES):
  1. Validates every completed task's outputs, row counts, exact sample identities, model identity,
     input evidence integrity, real GPU backend, Git SHA provenance, formal-vs-mock isolation, and
     strictly distinguishes runtime errors (disqualifying) from legitimate model unparseable/tie
     answers (scientific INVALID_OR_TIE).
  2. Runs G1-2x2 analysis independently if all 4 G1 arms are valid (never blocked by an E-Real failure).
  3. Runs E-Real analysis across all validated complete models (never blocked by a single failed model
     or failed G1 arm; explicitly marks partial model sets without disguising them as complete).
  4. Writes `RESULTS_INDEX.md`, runs leak-free packager + SHA-256 manifest, and writes
     `FINAL_DELIVERY_STATUS.json` (`COMPLETE_VERIFIED` vs `PARTIAL_WITH_FAILURES` vs
     `FAILED_NO_USABLE_MODULES`).
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

from .ereal_manifest_builder import EREAL_CONDITIONS
from .io_utils import (
    atomic_write_json,
    atomic_write_text,
    read_json,
    read_jsonl,
    resolve_git_sha,
    sha256_file,
    utcnow,
)
from .packager import package_pkg2_results
from .stats_ereal import analyze_ereal_suite
from .stats_g1 import analyze_g1_2x2, load_evcap_caption_records

EREAL_MODEL_KEYS: tuple[str, ...] = ("videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38")

EXPECTED_EREAL_MODEL_IDS: dict[str, str] = {
    "videollama": "videollama_evcap_frozen_v08",
    "mistral": "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
    "qwen35_27b": "Qwen/Qwen3.5-27B-FP8",
    "qwen38": "Qwen/Qwen3.8-27B-FP8",
}

EXPECTED_EREAL_REAL_BACKENDS: dict[str, str] = {
    "videollama": "EVCAP_VIDEOLLAMA_GPU_REAL",
    "mistral": "MISTRAL_VLLM_GPU_REAL",
    "qwen35_9b": "VLLM_GPU_REAL",
    "qwen35_27b": "VLLM_GPU_REAL",
    "qwen38": "VLLM_GPU_REAL",
}

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _find_g1_caption_file(task_dir: Path) -> Path | None:
    for pat in ("generated_captions.json", "*generated_captions.json"):
        cands = sorted(task_dir.glob(pat))
        if cands:
            return cands[0]
    ev_dir = task_dir / "eval_out"
    if ev_dir.is_dir():
        cands = sorted(ev_dir.glob("*generated_captions.json"))
        if cands:
            return cands[0]
    return None


def _is_mock_tag(row_or_receipt: dict[str, Any]) -> bool:
    if row_or_receipt.get("is_synthetic_mock") is True:
        return True
    bm = str(row_or_receipt.get("backend_mode", "")).upper()
    return ("MOCK" in bm) or ("SYNTHETIC" in bm)


def validate_formal_outputs(
    *,
    package_root: Path,
    runtime_root: Path,
    run_mode: str = "formal",
    expect_g1_formal_rows: int = 2990,
    expect_g1_heldout_rows: int = 2690,
    mock_mode: bool = False,
    expected_git_sha: str | None = None,
) -> dict[str, Any]:
    """Strictly validate outputs, sample identities, runtime-error separation, backend, and provenance."""
    git_sha = (expected_git_sha or resolve_git_sha(package_root)).lower()
    dev300_path = package_root / "manifests" / "dev300_queries.txt"
    dev300_ids = {ln.strip() for ln in dev300_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    man_name = "EREAL_SMOKE30_MANIFEST.jsonl" if run_mode == "smoke" else "EREAL_600_MANIFEST.jsonl"
    manifest_path = package_root / "manifests" / man_name
    man_items = read_jsonl(manifest_path)

    expected_ereal_keys: set[tuple[str, str]] = set()
    expected_evidence_text: dict[tuple[str, str], str] = {}
    expected_evidence_sha: dict[tuple[str, str], str] = {}
    for it in man_items:
        iid = str(it["item_id"])
        for cond in EREAL_CONDITIONS:
            k = (iid, cond)
            expected_ereal_keys.add(k)
            cobj = it["conditions"][cond]
            expected_evidence_text[k] = str(cobj.get("evidence") or "").strip()
            expected_evidence_sha[k] = str(cobj.get("evidence_sha256") or "")

    mode_dir = runtime_root / run_mode
    g1_val: dict[str, Any] = {}
    for arm in ("T7V1", "T1V7"):
        tid = f"g1_{arm}"
        tdir = mode_dir / tid
        p = _find_g1_caption_file(tdir)
        if p is None or not p.is_file():
            g1_val[tid] = {"valid": False, "reasons": ["MISSING_GENERATED_CAPTIONS_JSON"], "reason": "MISSING_GENERATED_CAPTIONS_JSON", "path": None}
            continue
        recs = load_evcap_caption_records(p)
        stems = [Path(str(r.get("image_name", ""))).stem for r in recs]
        unique_stems = set(stems)
        heldout = [s for s in stems if s not in dev300_ids]
        empty_preds = sum(1 for r in recs if not str(r.get("prediction", "")).strip())
        mock_rows = sum(1 for r in recs if _is_mock_tag(r))

        reasons: list[str] = []
        if expect_g1_formal_rows > 0 and len(recs) != expect_g1_formal_rows:
            reasons.append(f"ROW_COUNT_MISMATCH({len(recs)}!={expect_g1_formal_rows})")
        elif expect_g1_formal_rows == 0 and len(recs) == 0:
            reasons.append("EMPTY_CAPTIONS_FILE")
        if expect_g1_heldout_rows > 0 and len(heldout) != expect_g1_heldout_rows:
            reasons.append(f"HELDOUT_COUNT_MISMATCH({len(heldout)}!={expect_g1_heldout_rows})")
        if len(unique_stems) != len(recs):
            reasons.append(f"DUPLICATE_VIDEO_STEMS({len(recs) - len(unique_stems)})")
        if empty_preds > 0:
            reasons.append(f"EMPTY_PREDICTIONS({empty_preds})")

        receipt_p = tdir / "run_receipt.json"
        receipt_obj = read_json(receipt_p) if receipt_p.is_file() else None
        if not mock_mode:
            if mock_rows > 0:
                reasons.append(f"MOCK_CONTAMINATION_IN_FORMAL({mock_rows})")
            if receipt_obj is None:
                reasons.append("MISSING_G1_RUN_RECEIPT")
            else:
                if _is_mock_tag(receipt_obj) or receipt_obj.get("backend_mode") != "EVCAP_VIDEOLLAMA_GPU_REAL":
                    reasons.append(f"INVALID_G1_BACKEND({receipt_obj.get('backend_mode')})")
                rec_sha = str(receipt_obj.get("source_git_sha", "")).lower()
                if (not _HEX40_RE.fullmatch(rec_sha)) or (_HEX40_RE.fullmatch(git_sha) and rec_sha != git_sha):
                    reasons.append(f"G1_GIT_SHA_MISMATCH({rec_sha}!={git_sha})")

        valid = len(reasons) == 0
        g1_val[tid] = {
            "valid": valid,
            "path": str(p),
            "sha256": sha256_file(p),
            "n_rows": len(recs),
            "expected_rows": expect_g1_formal_rows,
            "n_unique_stems": len(unique_stems),
            "n_heldout_after_dev300": len(heldout),
            "expected_heldout": expect_g1_heldout_rows,
            "n_empty_predictions": empty_preds,
            "mock_contamination_n": mock_rows,
            "reasons": reasons,
            "reason": None if valid else "; ".join(reasons),
        }

    ereal_val: dict[str, Any] = {}
    for mkey in EREAL_MODEL_KEYS:
        tid = f"ereal_{mkey}"
        p = mode_dir / tid / "predictions.jsonl"
        if not p.is_file():
            ereal_val[tid] = {
                "valid": False,
                "model_key": mkey,
                "reasons": ["MISSING_PREDICTIONS_JSONL"],
                "reason": "MISSING_PREDICTIONS_JSONL",
                "path": None,
            }
            continue
        rows = read_jsonl(p)
        seen: set[tuple[str, str]] = set()
        dups = 0
        extra = 0
        n_runtime_errors = 0
        n_valid_parsed = 0
        n_valid_model_invalid_or_tie = 0
        model_id_mismatch_n = 0
        backend_mismatch_n = 0
        mock_contamination_n = 0
        git_sha_mismatch_n = 0
        evidence_mismatch_n = 0

        exp_mid = EXPECTED_EREAL_MODEL_IDS[mkey]
        exp_backend = EXPECTED_EREAL_REAL_BACKENDS[mkey]

        for r in rows:
            k = (str(r.get("item_id", "")), str(r.get("condition", "")))
            if k not in expected_ereal_keys:
                extra += 1
                continue
            if k in seen:
                dups += 1
                continue
            seen.add(k)

            # 1. Runtime error vs legitimate model invalid/tie output
            has_err = (r.get("ok") is not True) or bool(r.get("error"))
            if has_err:
                n_runtime_errors += 1
            else:
                let = r.get("parsed_letter")
                if let in ("A", "B", "C", "D") and not r.get("tie_detected"):
                    n_valid_parsed += 1
                else:
                    # Legitimate model unparseable response or exact logprob tie -> INVALID_OR_TIE (NOT runtime error)
                    n_valid_model_invalid_or_tie += 1

            # 2. Evidence / input condition integrity (when logged on row)
            if "evidence" in r and r["evidence"] is not None:
                if str(r["evidence"]).strip() != expected_evidence_text[k]:
                    evidence_mismatch_n += 1
            if "evidence_sha256" in r and r["evidence_sha256"]:
                if str(r["evidence_sha256"]) != expected_evidence_sha[k]:
                    evidence_mismatch_n += 1

            # 3. Formal-mode provenance, model identity, real GPU backend & mock isolation
            if not mock_mode:
                if _is_mock_tag(r):
                    mock_contamination_n += 1
                if str(r.get("backend_mode", "")) != exp_backend:
                    backend_mismatch_n += 1
                if str(r.get("model_id", "")) != exp_mid:
                    model_id_mismatch_n += 1
                r_sha = str(r.get("source_git_sha", "")).lower()
                if (not _HEX40_RE.fullmatch(r_sha)) or (_HEX40_RE.fullmatch(git_sha) and r_sha != git_sha):
                    git_sha_mismatch_n += 1

        missing = len(expected_ereal_keys) - len(seen)
        reasons = []
        if missing > 0:
            reasons.append(f"MISSING_KEYS({missing})")
        if dups > 0:
            reasons.append(f"DUPLICATE_KEYS({dups})")
        if extra > 0:
            reasons.append(f"EXTRA_UNEXPECTED_KEYS({extra})")
        if n_runtime_errors > 0:
            reasons.append(f"RUNTIME_ERRORS_PRESENT({n_runtime_errors})")
        if evidence_mismatch_n > 0:
            reasons.append(f"EVIDENCE_MISMATCH({evidence_mismatch_n})")
        if not mock_mode:
            if mock_contamination_n > 0:
                reasons.append(f"MOCK_CONTAMINATION_IN_FORMAL({mock_contamination_n})")
            if backend_mismatch_n > 0:
                reasons.append(f"BACKEND_MISMATCH({backend_mismatch_n},expected={exp_backend})")
            if model_id_mismatch_n > 0:
                reasons.append(f"MODEL_ID_MISMATCH({model_id_mismatch_n},expected={exp_mid})")
            if git_sha_mismatch_n > 0:
                reasons.append(f"GIT_SHA_MISMATCH({git_sha_mismatch_n},expected={git_sha})")

        valid = len(reasons) == 0
        ereal_val[tid] = {
            "valid": valid,
            "model_key": mkey,
            "expected_model_id": exp_mid,
            "expected_backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if mock_mode else exp_backend,
            "path": str(p),
            "sha256": sha256_file(p),
            "n_rows": len(rows),
            "expected_rows": len(expected_ereal_keys),
            "missing_keys": missing,
            "duplicate_keys": dups,
            "extra_unexpected_keys": extra,
            "runtime_errors_n": n_runtime_errors,
            "valid_parsed_n": n_valid_parsed,
            "valid_model_invalid_or_tie_n": n_valid_model_invalid_or_tie,
            "evidence_mismatch_n": evidence_mismatch_n,
            "model_id_mismatch_n": model_id_mismatch_n,
            "backend_mismatch_n": backend_mismatch_n,
            "mock_contamination_n": mock_contamination_n,
            "git_sha_mismatch_n": git_sha_mismatch_n,
            "ok_rate": round((n_valid_parsed + n_valid_model_invalid_or_tie) / max(1, len(expected_ereal_keys)), 4),
            "valid_parse_rate": round(n_valid_parsed / max(1, len(expected_ereal_keys)), 4),
            "reasons": reasons,
            "reason": None if valid else "; ".join(reasons),
        }

    receipt = {
        "schema": "uarcap_pkg2.output_validation.v2",
        "generated_utc": utcnow(),
        "git_commit_sha": git_sha,
        "run_mode": run_mode,
        "mock_mode": mock_mode,
        "g1_tasks": g1_val,
        "ereal_tasks": ereal_val,
        "all_7_tasks_valid": all(v["valid"] for v in g1_val.values()) and all(v["valid"] for v in ereal_val.values()),
    }
    atomic_write_json(runtime_root / "analysis" / "OUTPUT_VALIDATION_RECEIPT.json", receipt)
    return receipt


def _write_results_index_md(
    *,
    out_md: Path,
    delivery_status: dict[str, Any],
    g1_report: dict[str, Any] | None,
    ereal_report: dict[str, Any] | None,
) -> None:
    lines = [
        "# UARCap Package 2 — Automatic Delivery & Results Index",
        "",
        f"- **Generated UTC:** `{delivery_status['generated_utc']}`",
        f"- **Git Commit SHA:** `{delivery_status['git_commit_sha']}`",
        f"- **Final Delivery Status:** **`{delivery_status['delivery_status']}`**",
        f"- **Queue Status:** `{delivery_status['queue_status']}`",
        f"- **Data Authenticity:** `{delivery_status['data_authenticity_banner']}`",
        "",
        "## 1. Per-Task Output Validation",
        "",
        "| Task | Valid | Rows / Expected | Runtime Err | Valid Model Invalid/Tie | SHA-256 (prefix) | Note |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for grp in ("g1_tasks", "ereal_tasks"):
        for tid, info in delivery_status["validation"][grp].items():
            sha_p = (info.get("sha256") or "NONE")[:16]
            lines.append(
                f"| `{tid}` | `{'PASS' if info['valid'] else 'FAIL'}` | "
                f"{info.get('n_rows', 0)}/{info.get('expected_rows', 0)} | "
                f"{info.get('runtime_errors_n', 0)} | {info.get('valid_model_invalid_or_tie_n', 0)} | "
                f"`{sha_p}` | {info.get('reason') or 'OK'} |"
            )

    lines += ["", "## 2. Independent Module Analysis Status", ""]
    lines.append(f"- **G1-2x2 Module:** `{delivery_status['modules']['g1_2x2']['status']}`")
    if g1_report:
        c = g1_report["contrasts"]
        lines.append(
            f"  - $n={g1_report['n_videos']}$ ({g1_report['n_source_clusters']} clusters), "
            f"text main = `{c['text_main_effect']['estimate']:+.3f}` "
            f"(Holm $p={c['text_main_effect']['holm_p']:.3g}$), visual main = `{c['visual_main_effect']['estimate']:+.3f}` "
            f"(Holm $p={c['visual_main_effect']['holm_p']:.3g}$), interaction = `{c['interaction_text_x_visual']['estimate']:+.3f}` "
            f"(Holm $p={c['interaction_text_x_visual']['holm_p']:.3g}$)"
        )
        lines.append(f"  - Outcome classification: `{g1_report['outcome_interpretation']['classification']}`")

    lines.append(f"- **E-Real Module:** `{delivery_status['modules']['e_real']['status']}`")
    if ereal_report:
        lines.append(f"  - Models analyzed ({len(ereal_report['models_evaluated'])}/5): `{', '.join(ereal_report['models_evaluated'])}`")
        if delivery_status["modules"]["e_real"].get("incomplete_models"):
            lines.append(f"  - Incomplete / disqualified models: `{', '.join(delivery_status['modules']['e_real']['incomplete_models'])}`")
        for mk in ereal_report["models_evaluated"]:
            ac = ereal_report["per_model"][mk]["accuracy_contrasts"]
            lines.append(
                f"  - `{mk}`: H1 $\\Delta_{{\\text{{pack}}}}$ = `{ac['H1_Delta_pack']['estimate']:+.2f}` pp "
                f"(Holm $p={ac['H1_Delta_pack']['holm_p']:.3g}$), H2 $\\Delta_{{\\text{{dilute}}}}$ = `{ac['H2_Delta_dilute_matched']['estimate']:+.2f}` pp "
                f"(Holm $p={ac['H2_Delta_dilute_matched']['holm_p']:.3g}$), H3 $\\Delta_{{\\text{{pos}}}}$ = `{ac['H3_Delta_pos_TOP1_minus_TOP7']['estimate']:+.2f}` pp"
            )

    lines += [
        "",
        "## 3. Packaged Delivery Artifacts",
        "",
        f"- **Packaged Files:** `{delivery_status['packaging']['n_files_packaged']}`",
        f"- **SHA-256 Sums File:** `{delivery_status['packaging']['sha256sums_file']}`",
        f"- **Tarball File:** `{delivery_status['packaging']['tarball_file']}`",
    ]
    atomic_write_text(out_md, "\n".join(lines) + "\n")


def finalize_pkg2_delivery(
    *,
    config_path: Path,
    package_root: Path,
    runtime_root: Path,
    run_mode: str = "formal",
    n_boot: int = 2000,
    mock_mode: bool = False,
    g1_python_executable: str | None = None,
    g1_t1v1_override: Path | None = None,
    g1_t7v7_override: Path | None = None,
    include_tarball: bool = True,
    expected_git_sha: str | None = None,
) -> dict[str, Any]:
    """Run fault-isolated validation, G1 & E-Real analyses, RESULTS_INDEX, packaging, and final status."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    git_sha = (expected_git_sha or resolve_git_sha(package_root)).lower()

    state_p = runtime_root / f"runtime_state_{run_mode}.json"
    queue_state = read_json(state_p) if state_p.exists() else {"status": "MISSING"}
    queue_status = str(queue_state.get("status", "UNKNOWN"))

    # 1. Strict output & provenance validation
    val = validate_formal_outputs(
        package_root=package_root,
        runtime_root=runtime_root,
        run_mode=run_mode,
        expect_g1_formal_rows=0 if mock_mode else (8 if run_mode == "smoke" else 2990),
        expect_g1_heldout_rows=0 if mock_mode else (0 if run_mode == "smoke" else 2690),
        mock_mode=mock_mode,
        expected_git_sha=git_sha,
    )

    analysis_dir = runtime_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    delivery_dir = runtime_root / "delivery"
    delivery_dir.mkdir(parents=True, exist_ok=True)

    # 2. Fault-isolated G1-2x2 analysis
    g1_out_path = analysis_dir / ("G1_2X2_MOCK_ANALYSIS.json" if mock_mode else "G1_2X2_FORMAL_ANALYSIS.json")
    g1_report: dict[str, Any] | None = None
    g1_mod: dict[str, Any] = {"status": "SKIPPED_INCOMPLETE", "error": None, "analysis_file": None}

    t7v1_info = val["g1_tasks"]["g1_T7V1"]
    t1v7_info = val["g1_tasks"]["g1_T1V7"]
    a1_path = g1_t1v1_override if g1_t1v1_override is not None else Path(bn["frozen_A1_pred_or_zip"])
    a7_path = g1_t7v7_override if g1_t7v7_override is not None else Path(bn["frozen_A7_pred_or_zip"])

    if t7v1_info["valid"] and t1v7_info["valid"] and a1_path.is_file() and a7_path.is_file():
        try:
            if g1_python_executable and not mock_mode:
                cmd = [
                    g1_python_executable,
                    "-m",
                    "uarcap_pkg2.cli",
                    "analyze-g1",
                    "--t1v1",
                    str(a1_path),
                    "--t7v1",
                    str(t7v1_info["path"]),
                    "--t1v7",
                    str(t1v7_info["path"]),
                    "--t7v7",
                    str(a7_path),
                    "--dev300-txt",
                    str(package_root / "manifests" / "dev300_queries.txt"),
                    "--videodatainfo",
                    bn["msrvtt_videodatainfo"],
                    "--out",
                    str(g1_out_path),
                    "--n-boot",
                    str(n_boot),
                ]
                merged_env = dict(os.environ)
                merged_env["PYTHONPATH"] = (
                    f"{package_root / 'src'}:{merged_env['PYTHONPATH']}"
                    if merged_env.get("PYTHONPATH")
                    else str(package_root / "src")
                )
                merged_env["UARCAP_PKG2_GIT_SHA"] = git_sha
                proc = subprocess.run(cmd, env=merged_env, capture_output=True, text=True, timeout=600)
                if proc.returncode != 0:
                    raise RuntimeError(f"analyze-g1 exited {proc.returncode}: {proc.stderr[-500:]}")
                g1_report = read_json(g1_out_path)
            else:
                dev_ids = set() if mock_mode else {
                    ln.strip()
                    for ln in (package_root / "manifests" / "dev300_queries.txt").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                }
                g1_report = analyze_g1_2x2(
                    arm_paths={
                        "T1V1": a1_path,
                        "T7V1": Path(t7v1_info["path"]),
                        "T1V7": Path(t1v7_info["path"]),
                        "T7V7": a7_path,
                    },
                    excluded_dev_ids=dev_ids,
                    source_cluster_map={},
                    out_json_path=g1_out_path,
                    n_boot=n_boot,
                    is_synthetic_mock=mock_mode,
                    git_commit_sha=git_sha,
                )
            g1_mod = {"status": "COMPLETED", "error": None, "analysis_file": str(g1_out_path)}
        except Exception as exc:
            g1_mod = {"status": "ANALYSIS_ERROR", "error": str(exc), "analysis_file": None}
    else:
        missing_parts = []
        if not t7v1_info["valid"]:
            missing_parts.append(f"g1_T7V1({t7v1_info.get('reason')})")
        if not t1v7_info["valid"]:
            missing_parts.append(f"g1_T1V7({t1v7_info.get('reason')})")
        if not a1_path.is_file():
            missing_parts.append("frozen_A1")
        if not a7_path.is_file():
            missing_parts.append("frozen_A7")
        g1_mod["error"] = f"Missing or invalid inputs: {', '.join(missing_parts)}"

    # 3. Fault-isolated E-Real analysis (analyzes all validated complete models even if some failed!)
    ereal_out_path = analysis_dir / ("EREAL_MOCK_ANALYSIS.json" if mock_mode else "EREAL_FORMAL_ANALYSIS.json")
    ereal_report: dict[str, Any] | None = None
    valid_ereal_paths: dict[str, Path] = {}
    incomplete_ereal: list[str] = []
    for mkey in EREAL_MODEL_KEYS:
        info = val["ereal_tasks"][f"ereal_{mkey}"]
        if info["valid"]:
            valid_ereal_paths[mkey] = Path(info["path"])
        else:
            incomplete_ereal.append(mkey)

    ereal_mod: dict[str, Any] = {
        "status": "SKIPPED_NO_VALID_MODELS",
        "complete_models": list(valid_ereal_paths.keys()),
        "incomplete_models": incomplete_ereal,
        "error": None,
        "analysis_file": None,
    }
    if valid_ereal_paths:
        try:
            man_name = "EREAL_SMOKE30_MANIFEST.jsonl" if run_mode == "smoke" else "EREAL_600_MANIFEST.jsonl"
            ereal_report = analyze_ereal_suite(
                manifest_path=package_root / "manifests" / man_name,
                model_pred_paths=valid_ereal_paths,
                out_json_path=ereal_out_path,
                n_boot=n_boot,
                git_commit_sha=git_sha,
                incomplete_models=incomplete_ereal,
            )
            ereal_mod["status"] = "COMPLETED_ALL_5_MODELS" if not incomplete_ereal else "PARTIAL_MODELS_ANALYZED"
            ereal_mod["analysis_file"] = str(ereal_out_path)
        except Exception as exc:
            ereal_mod["status"] = "ANALYSIS_ERROR"
            ereal_mod["error"] = str(exc)

    # 4. Honest delivery_status (NEVER disguise PARTIAL_WITH_FAILURES as COMPLETE_VERIFIED!)
    g1_ok = g1_mod["status"] == "COMPLETED"
    er_full_ok = ereal_mod["status"] == "COMPLETED_ALL_5_MODELS"
    any_module_usable = g1_ok or (ereal_mod["status"] in ("COMPLETED_ALL_5_MODELS", "PARTIAL_MODELS_ANALYZED"))

    if queue_status == "COMPLETED" and val["all_7_tasks_valid"] and g1_ok and er_full_ok:
        final_status = "COMPLETE_VERIFIED"
    elif any_module_usable:
        final_status = "PARTIAL_WITH_FAILURES"
    else:
        final_status = "FAILED_NO_USABLE_MODULES"

    banner = "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if mock_mode else "REAL_GPU_EXPERIMENTAL_DELIVERY"
    prelim_status = {
        "schema": "uarcap_pkg2.final_delivery_status.v1",
        "generated_utc": utcnow(),
        "git_commit_sha": git_sha,
        "run_mode": run_mode,
        "data_authenticity_banner": banner,
        "is_synthetic_mock": mock_mode,
        "queue_status": queue_status,
        "delivery_status": final_status,
        "validation": val,
        "modules": {"g1_2x2": g1_mod, "e_real": ereal_mod},
        "packaging": {},
    }
    pack_man = package_pkg2_results(
        runtime_root=runtime_root,
        out_dir=delivery_dir,
        include_tarball=include_tarball,
        git_commit_sha=git_sha,
    )
    prelim_status["packaging"] = {
        "n_files_packaged": pack_man["n_files_packaged"],
        "n_files_skipped_by_guard": pack_man["n_files_skipped_by_guard"],
        "sha256sums_file": pack_man["sha256sums_file"],
        "tarball_file": pack_man["tarball_file"],
        "tarball_sha256": pack_man["tarball_sha256"],
    }
    _write_results_index_md(
        out_md=delivery_dir / "RESULTS_INDEX.md",
        delivery_status=prelim_status,
        g1_report=g1_report,
        ereal_report=ereal_report,
    )
    atomic_write_json(delivery_dir / "FINAL_DELIVERY_STATUS.json", prelim_status)
    return prelim_status
