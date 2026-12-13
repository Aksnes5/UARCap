#!/usr/bin/env python3
"""Laptop-Side Heavy-Lifting Analyzer for Returned Zero-Token Server Audit Bundles (Section 6).

Consumes a verified bundle imported by `import_server_audit.py` and produces:
  - `LAPTOP_SERVER_AUDIT_DECISION.json`
  - `LAPTOP_SERVER_AUDIT_DIAGNOSIS_ZH.md`

Performs all decision logic locally on the laptop (zero server LLM tokens!):
  1. Verifies `SHA256SUMS.txt` again before analysis
  2. Grades S01 production impact (A / B / C / D / UNKNOWN) + affected GPU hours + rerun decision
  3. Audits P5 historical `calib_cand_*` dev300 coverage & policy provenance
  4. Diagnoses F4 vs F5 real input equivalence & prompt token budget differences
  5. Evaluates cross-split 4-pair media overlap & P7/P9 asset readiness
  6. Generates concrete, authorized-only next engineering & deployment recommendations
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

try:
    from .import_server_audit import verify_sha256sums_file
except ImportError:  # pragma: no cover
    from import_server_audit import verify_sha256sums_file  # type: ignore


def _load(bundle_dir: Path, filename: str) -> dict[str, Any]:
    p = bundle_dir / filename
    if not p.is_file():
        return {"status": "FILE_MISSING", "filename": filename}
    return json.loads(p.read_text(encoding="utf-8-sig"))


def analyze_verified_audit_bundle(bundle_dir: Path, out_dir: Path | None = None) -> dict[str, Any]:
    sha_check = verify_sha256sums_file(bundle_dir)
    if not sha_check["ok"]:
        raise ValueError(f"Refusing to analyze unverified bundle: {sha_check}")

    s01_inv = _load(bundle_dir, "S01_PRODUCTION_FRAME_INVENTORY.json")
    s01_ldr = _load(bundle_dir, "S01_ACTUAL_LOADER_IDENTITY.json")
    s01_aff = _load(bundle_dir, "S01_AFFECTED_VIDEO_IDS.json")
    s01_imp = _load(bundle_dir, "S01_PRIOR_RESULTS_IMPACT.json")
    p5 = _load(bundle_dir, "P5_HISTORICAL_CALIBRATION_AUDIT.json")
    f45 = _load(bundle_dir, "F4_F5_REAL_INPUT_EVIDENCE.json")
    cross = _load(bundle_dir, "CROSS_SPLIT_MEDIA_AUDIT.json")
    rt = _load(bundle_dir, "RUNTIME_IDENTITY_AUDIT.json")
    p79 = _load(bundle_dir, "P7_P9_REAL_ASSET_STATUS.json")
    m45 = _load(bundle_dir, "M4_M5_RECOVERY_READINESS.json")

    scenario_code = str(s01_imp.get("scenario_code") or (s01_inv.get("impact_scenario") or {}).get("code") or "UNKNOWN")
    overall_verdict = str(s01_imp.get("overall_verdict") or s01_inv.get("overall_verdict") or "UNKNOWN")
    n_affected = int(s01_aff.get("affected_video_ids_total") or 0)

    # S01 decision tree
    if scenario_code == "A":
        s01_action = "NO_GPU_RERUN_NEEDED_FOR_S01"
        s01_explain_zh = "已核实的正式 MSR-VTT 视频行未发现 S01 缺帧单图退化，无需因 S01 重跑已有 130+ GPU 小时实验（但仍不排除其他非 S01 风险）。"
    elif scenario_code in ("C_LIMITED", "D_SYSTEMIC"):
        s01_action = "SCOPED_GPU_RERUN_REQUIRES_ADVISOR_APPROVAL"
        s01_explain_zh = f"已证实 {n_affected} 条真实视频触发单图退化（{scenario_code}），需按 S01_PRIOR_RESULTS_IMPACT.json 核定最小受影响任务重跑范围。"
    else:
        s01_action = "COMPLETE_MISSING_VERIFICATION_BEFORE_DECIDING_RERUN"
        s01_explain_zh = f"当前 S01 处于 {scenario_code} / {overall_verdict}（缺少 manifest/caption/全量解码或读取器身份验证），暂不建议启动 GPU 重跑，先补齐缺失核验项。"

    # Cross-split leakage determination
    same_url_pairs = [p for p in cross.get("pairs", []) if p.get("same_official_url") is True]
    high_cos_pairs = [p for p in cross.get("pairs", []) if isinstance(p.get("xclip_cosine_similarity"), (int, float)) and p["xclip_cosine_similarity"] >= 0.95]

    # P7 / P9 readiness
    p7_missing = [k for k, v in (p79.get("p7_msvd") or {}).items() if not v.get("exists")]
    p9_missing = list((p79.get("p9_vidhalluc") or {}).get("missing_files", []))
    p9_align = (p79.get("p9_vidhalluc") or {}).get("alignment_audit_600q_598v")

    # M4/M5 & safe deployment recommendations
    recommendations: list[str] = [s01_action]
    if (m45.get("milestone__M4_P2_QFES_FREEZE") or {}).get("state") == "FAILED" or (
        m45.get("milestone__M5_P2_QFES_CORE_24") or {}
    ).get("state") == "FAILED":
        recommendations.append("M4_M5_ZERO_GPU_RECOVERY_READY_AT_NEXT_CLEAN_WINDOW")
    if p9_missing:
        recommendations.append(f"P9_VIDHALLUC_STILL_MISSING_{len(p9_missing)}_ASSETS")
    if p7_missing:
        recommendations.append(f"P7_MSVD_MISSING_{len(p7_missing)}_ASSETS")

    decision = {
        "schema": "uarcap_v3.laptop_server_audit_decision.v1",
        "verified_bundle_dir": str(bundle_dir),
        "sha256_checked_files": sha_check["n_checked"],
        "s01": {
            "overall_verdict": overall_verdict,
            "scenario_code": scenario_code,
            "layout_status": s01_inv.get("layout_status"),
            "decode_status": s01_inv.get("decode_status"),
            "identity_status": s01_inv.get("identity_status"),
            "affected_video_ids_total": n_affected,
            "completed_msrvtt_gpu_hours": s01_imp.get("completed_msrvtt_gpu_hours"),
            "action": s01_action,
            "explanation_zh": s01_explain_zh,
            "blockers": s01_inv.get("blockers", []),
        },
        "p5_calibration": {
            "status": p5.get("status"),
            "n_calib_cands_found": p5.get("n_calib_cands_found", 0),
            "all_candidates_exact_dev300": p5.get("all_candidates_exact_dev300"),
        },
        "f4_f5_input_evidence": {
            "status": f45.get("status"),
            "tokenizer_mode": f45.get("tokenizer_mode"),
            "span_trace_status": f45.get("span_trace_status"),
            "by_k": f45.get("by_k", {}),
            "dev300_gate_vs_formal": f45.get("dev300_gate_vs_formal", {}),
        },
        "cross_split_media": {
            "status": cross.get("status"),
            "n_pairs_same_official_url": len(same_url_pairs),
            "n_pairs_xclip_cos_ge_095": len(high_cos_pairs),
        },
        "runtime_identity": {
            "worker": rt.get("worker"),
            "gpu_lock_exists": (rt.get("gpu_lock") or {}).get("exists"),
            "git_head": (rt.get("git_repo") or {}).get("head_sha", {}).get("stdout"),
            "n_receipts": (rt.get("model_load_audit_from_receipts") or {}).get("n_receipts"),
            "missing_keys_distribution": (rt.get("model_load_audit_from_receipts") or {}).get("n_missing_keys"),
        },
        "p7_p9_readiness": {
            "p7_missing": p7_missing,
            "p9_missing": p9_missing,
            "p9_alignment_status": p9_align.get("status") if isinstance(p9_align, dict) else "NOT_RUN",
        },
        "m4_m5_readiness": m45,
        "recommended_next_actions": recommendations,
    }

    target_dir = out_dir or bundle_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "LAPTOP_SERVER_AUDIT_DECISION.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    md_lines = [
        "# UARCap V3 轻薄本端服务器只读核验深度诊断报告",
        "",
        f"- **已校验审计包目录**：`{bundle_dir}`（`SHA256SUMS.txt` 全部 {sha_check['n_checked']} 项通过）",
        "",
        "## 1. S01 视频输入真实影响分级",
        "",
        f"- **综合结论**：`{overall_verdict}` / 场景 `{scenario_code}`",
        f"- **子门禁状态**：布局=`{s01_inv.get('layout_status')}`，解码=`{s01_inv.get('decode_status')}`，身份=`{s01_inv.get('identity_status')}`",
        f"- **确认受影响视频数**：`{n_affected}`",
        f"- **处置建议**：`{s01_action}` — {s01_explain_zh}",
        "",
        "## 2. P5 历史开发集校准核查",
        "",
        f"- **状态**：`{p5.get('status')}`（发现 `calib_cand_*` 数量：`{p5.get('n_calib_cands_found', 0)}`，全部严格 300/300=`{p5.get('all_candidates_exact_dev300')}`）",
        "",
        "## 3. F4 / F5 真实输入与 Token 预算差异",
        "",
        f"- **状态**：`{f45.get('status')}`，Tokenizer 模式：`{f45.get('tokenizer_mode')}`，逐段删段轨迹：`{f45.get('span_trace_status')}`",
        f"- **按 k 汇总**：`{json.dumps(f45.get('by_k', {}), ensure_ascii=False)}`",
        f"- **dev300 门内与正式输入对比**：`{json.dumps(f45.get('dev300_gate_vs_formal', {}), ensure_ascii=False)}`",
        "",
        "## 4. 跨划分 4 对高重合媒体、P7/P9 资产与运行态身份",
        "",
        f"- **跨划分 4 对同官方 URL 数**：`{len(same_url_pairs)}`；**X-CLIP 余弦 >= 0.95 数**：`{len(high_cos_pairs)}`",
        f"- **P7 缺失资产**：`{p7_missing}`；**P9 缺失资产**：`{p9_missing}`；**P9 600题/598视频对齐状态**：`{decision['p7_p9_readiness']['p9_alignment_status']}`",
        f"- **Worker 运行状态**：`{rt.get('worker')}`；**M4/M5 状态**：`M4={(m45.get('milestone__M4_P2_QFES_FREEZE') or {}).get('state')}`, `M5={(m45.get('milestone__M5_P2_QFES_CORE_24') or {}).get('state')}`",
        "",
        "## 5. 推荐后续动作（均需操作者显式授权）",
        "",
    ]
    for act in recommendations:
        md_lines.append(f"- `{act}`")

    (target_dir / "LAPTOP_SERVER_AUDIT_DIAGNOSIS_ZH.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8", newline="\n"
    )
    return decision


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze a verified UARCap V3 server audit bundle on the laptop.")
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    dec = analyze_verified_audit_bundle(args.bundle_dir, args.out_dir)
    print(json.dumps(dec["s01"], ensure_ascii=False, indent=2))
    print("Recommended actions:", dec["recommended_next_actions"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
