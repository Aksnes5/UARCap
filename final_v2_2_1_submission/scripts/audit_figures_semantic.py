#!/usr/bin/env python3
"""
UARCap v2.2.1 — Deep Field-Level Provenance, Live Matplotlib Artist, Reproducibility,
and Publication Document Semantic Audit.

Portable script (zero machine-specific absolute paths) that:
1. Verifies portability (0 hardcoded machine paths across scripts/).
2. Verifies SHA-256 checksums of all frozen files in evidence_inputs/SOURCE_HASH_MANIFEST.json.
3. Independently re-runs scripts/recompute_n4_gen_letter_cgm.py in-memory from bundled
   N4_MANIFEST.jsonl and qwen35_9b_n4_a0_neg_slice.jsonl and asserts exact parity with
   evidence_inputs/n4_gen_letter_cgm_receipt.json.
4. Resolves and numerically verifies 100% of records in audit/FIGURE_DATA_PROVENANCE.json
   (all 137 fields):
   - Unconditionally fails on unknown source_file (not in SOURCE_HASH_MANIFEST.json),
     SHA-256 mismatches, duplicate (figure, panel, series, model, condition) keys,
     missing required fields, or unresolvable locators.
   - Directly resolves every JSON/CSV source_locator, ci_locator, and p_locator against
     frozen files and checks value, CI bounds, p-value, denominator, unit, and stat_method.
   - Independently resolves derived_inputs and evaluates derived_formula via safe AST
     arithmetic for every derived statistic.
5. Directly inspects LIVE Matplotlib artists (Line2D, LineCollection errorbars, Rectangle
   bars, Annotation arrows, Text strings and font sizes) by invoking
   generate_publication_figures.generate_all(..., save_files=False, return_figs=True),
   and cross-checks on-disk figures/*.pdf vs. latex/figures/*.pdf SHA-256 parity and
   PyMuPDF extracted text & rendered font sizes (including Fig. 1 >= 7.0 pt check).
6. Audits LaTeX logs (0 Overfull hbox, 0 undefined refs/cites), BibTeX 58/58 coverage,
   0 resizebox, 0 Type3 fonts, Fig. 3 pointwise-vs-Holm clarification, absence of
   unqualified absolute phrasing ('leakage-free', 'strictly disjoint', 'leak-free') in
   Main, and synced MD/DOCX outputs.
7. Renders every page of Main & Supplement PDFs to preview_pages/ and builds
   PAPER_PREVIEW_CONTACT_SHEET_v2.2.1.png.

Outputs: audit/FIGURE_SEMANTIC_AUDIT.json
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import operator
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.patches import Rectangle
from matplotlib.text import Annotation
import numpy as np
import pymupdf
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def p_to_stars_strict(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def check_portability(scripts_dir: Path) -> dict[str, Any]:
    bad_patterns = [r"[A-Za-z]:\\Antigravity", r"[A-Za-z]:/Antigravity", r"C:\\Users\\"]
    hits: list[dict[str, Any]] = []
    for pyf in sorted(scripts_dir.glob("*.py")):
        txt = pyf.read_text(encoding="utf-8")
        for idx, line in enumerate(txt.splitlines(), 1):
            if pyf.name == "audit_figures_semantic.py" and "bad_patterns" in line:
                continue
            for pat in bad_patterns:
                if re.search(pat, line):
                    hits.append({"file": pyf.name, "line": idx, "pattern": pat, "text": line.strip()})
    return {"passed": len(hits) == 0, "absolute_path_hits": hits}


def verify_evidence_hashes(ev_dir: Path) -> dict[str, Any]:
    manifest = json.loads((ev_dir / "SOURCE_HASH_MANIFEST.json").read_text(encoding="utf-8"))
    results = []
    all_ok = True
    for rel, meta in manifest.items():
        p = ev_dir / rel
        if not p.exists():
            all_ok = False
            results.append({"file": rel, "exists": False, "sha256_match": False})
            continue
        actual = sha256_file(p)
        ok = actual == meta["sha256"]
        if not ok:
            all_ok = False
        results.append({"file": rel, "exists": True, "sha256_match": ok, "sha256": actual})
    return {"passed": all_ok, "checked_files": len(results), "details": results}


def verify_gen_letter_recomputation(root: Path) -> dict[str, Any]:
    """Item 8: Independently run recompute_n4_gen_letter_cgm.py in-memory and assert exact parity."""
    import recompute_n4_gen_letter_cgm as rmod

    ev = root / "evidence_inputs"
    saved = json.loads((ev / "n4_gen_letter_cgm_receipt.json").read_text(encoding="utf-8"))
    live = rmod.recompute_receipt(
        ev / "N4_MANIFEST.jsonl",
        ev / "qwen35_9b_n4_a0_neg_slice.jsonl",
    )

    checks: list[dict[str, Any]] = []

    def chk_num(name: str, a: float, b: float, tol: float = 1e-12) -> None:
        checks.append({"check": name, "saved": a, "recomputed": b, "passed": abs(a - b) <= tol})

    chk_num("A0_accuracy", float(saved["A0_accuracy"]), float(live["A0_accuracy"]))
    chk_num("NEG_accuracy", float(saved["NEG_accuracy"]), float(live["NEG_accuracy"]))
    s_cgm = saved["GEN_NEG_minus_A0_cgm"]
    l_cgm = live["GEN_NEG_minus_A0_cgm"]
    chk_num("estimate", float(s_cgm["estimate"]), float(l_cgm["estimate"]))
    chk_num("se_cgm", float(s_cgm["se_cgm"]), float(l_cgm["se_cgm"]))
    p_key = "p_float" if "p_float" in s_cgm else "p_value"
    chk_num("p_value", float(s_cgm[p_key]), float(l_cgm[p_key]), tol=1e-15)
    chk_num("ci_lo", float(s_cgm["ci95_cluster_bootstrap_envelope"][0]), float(l_cgm["ci95_cluster_bootstrap_envelope"][0]))
    chk_num("ci_hi", float(s_cgm["ci95_cluster_bootstrap_envelope"][1]), float(l_cgm["ci95_cluster_bootstrap_envelope"][1]))

    sr = saved.get("reproducibility", {})
    lr = live.get("reproducibility", {})
    meta_ok = (
        saved.get("n") == 300
        and live.get("n") == 300
        and sr.get("random_seed") == 20261202
        and sr.get("n_boot") == 2000
        and bool(sr.get("join_keys"))
        and sr.get("input_manifest_sha256") == lr.get("input_manifest_sha256")
        and sr.get("input_predictions_sha256") == lr.get("input_predictions_sha256")
        and sr.get("stats_library_sha256") == lr.get("stats_library_sha256")
    )
    checks.append({"check": "reproducibility_metadata_and_input_hashes", "passed": meta_ok})
    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


def _safe_eval_formula(expr: str, env: dict[str, float]) -> float:
    """Evaluate simple arithmetic formula over named numeric inputs using Python AST."""
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(f"Unknown formula variable: {node.id}")
            return float(env[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return float(ops[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return float(ops[type(node.op)](_eval(node.operand)))
        raise ValueError(f"Unsupported AST node in formula: {ast.dump(node)}")

    tree = ast.parse(expr, mode="eval")
    return _eval(tree)


def _resolve_json_path(obj: Any, path: str) -> Any:
    """Resolve dotted JSON path supporting keys containing dots (e.g. 'Qwen/Qwen3.8-27B-FP8|ARM_A3')."""
    cur = obj
    rem = path
    while rem:
        if isinstance(cur, dict):
            if rem in cur:
                return cur[rem]
            # Greedy longest matching key followed by '.'
            matched_key = None
            for k in sorted(cur.keys(), key=len, reverse=True):
                if rem.startswith(k + "."):
                    matched_key = k
                    break
            if matched_key is None:
                raise KeyError(f"JSON key not found for remaining path '{rem}' (available sample: {list(cur.keys())[:6]})")
            cur = cur[matched_key]
            rem = rem[len(matched_key) + 1:]
        elif isinstance(cur, list):
            parts = rem.split(".", 1)
            idx = int(parts[0])
            cur = cur[idx]
            rem = parts[1] if len(parts) > 1 else ""
        else:
            raise KeyError(f"Cannot descend into scalar {type(cur).__name__} with remaining path '{rem}'")
    return cur


def _resolve_locator(root: Path, source_file: str, locator: str, cache: dict[str, Any]) -> Any:
    """Resolve a JSON or CSV locator against a frozen file under evidence_inputs/."""
    fpath = root / source_file
    if not fpath.exists():
        raise FileNotFoundError(f"Missing source_file: {source_file}")

    if locator.startswith("csv:"):
        if source_file not in cache:
            with fpath.open("r", encoding="utf-8-sig", newline="") as f:
                cache[source_file] = list(csv.DictReader(f))
        rows: list[dict[str, str]] = cache[source_file]
        body = locator[4:]
        if "->" not in body:
            raise ValueError(f"Invalid CSV locator (missing '->'): {locator}")
        cond_part, col_part = body.split("->", 1)
        filters = [kv.split("=", 1) for kv in cond_part.split("&") if kv]
        matched = [r for r in rows if all(r.get(k) == v for k, v in filters)]
        if len(matched) != 1:
            raise KeyError(f"CSV locator '{locator}' matched {len(matched)} rows (expected exactly 1)")
        row = matched[0]
        cols = [c.strip() for c in col_part.split(",")]
        for c in cols:
            if c not in row:
                raise KeyError(f"CSV column '{c}' missing in {source_file}")
        if len(cols) == 1:
            return float(row[cols[0]])
        return [float(row[c]) for c in cols]

    # JSON locator
    if source_file not in cache:
        cache[source_file] = json.loads(fpath.read_text(encoding="utf-8"))
    data = cache[source_file]
    if "," in locator and not locator.startswith("derived:"):
        parts = [p.strip() for p in locator.split(",")]
        return [float(_resolve_json_path(data, p)) for p in parts]
    return _resolve_json_path(data, locator)


def audit_provenance_records(root: Path) -> dict[str, Any]:
    """Items 1 & 2: 100% field-level verification, strict unknown source failure,
    duplicate/missing/invalid-locator checks, and independent derived formula evaluation."""
    ev = root / "evidence_inputs"
    prov = json.loads((root / "audit" / "FIGURE_DATA_PROVENANCE.json").read_text(encoding="utf-8"))
    records = prov.get("records", [])

    manifest = json.loads((ev / "SOURCE_HASH_MANIFEST.json").read_text(encoding="utf-8"))
    file_hashes = {f"evidence_inputs/{rel}": sha256_file(ev / rel) for rel in manifest}

    required_keys = [
        "figure", "panel", "series", "value", "value_scale", "unit", "model", "condition",
        "denominator_n", "stat_method", "multiplicity_family", "source_file",
        "source_file_sha256", "source_locator",
    ]
    allowed_units = {
        "cosine_delta", "PTB_CIDEr_x100_delta", "PTB_CIDEr_x100", "pp",
        "item_count", "percent", "pure_python_CIDErD_x100", "score_0_1", "configs_per_item",
    }

    missing_fields: list[dict[str, Any]] = []
    unknown_source_files: list[dict[str, Any]] = []
    hash_mismatches: list[dict[str, Any]] = []
    duplicate_records: list[dict[str, Any]] = []
    invalid_metadata: list[dict[str, Any]] = []
    ci_violations: list[dict[str, Any]] = []
    locator_failures: list[dict[str, Any]] = []
    value_mismatches: list[dict[str, Any]] = []
    ci_mismatches: list[dict[str, Any]] = []
    p_mismatches: list[dict[str, Any]] = []

    seen_keys: set[tuple[str, str, str, str, str]] = set()
    figures_seen: set[str] = set()
    cache: dict[str, Any] = {}
    direct_verified = 0
    derived_verified = 0
    ci_verified = 0
    p_verified = 0

    for idx, r in enumerate(records):
        figures_seen.add(str(r.get("figure", "")))
        for k in required_keys:
            if k not in r or r[k] in (None, ""):
                missing_fields.append({"record_idx": idx, "missing": k})

        # Strict duplicate detection
        rec_key = (
            str(r.get("figure", "")),
            str(r.get("panel", "")),
            str(r.get("series", "")),
            str(r.get("model", "")),
            str(r.get("condition", "")),
        )
        if rec_key in seen_keys:
            duplicate_records.append({"record_idx": idx, "key": list(rec_key)})
        seen_keys.add(rec_key)

        # Metadata checks: denominator, unit, stat_method
        denom = r.get("denominator_n")
        if not isinstance(denom, int) or denom <= 0:
            invalid_metadata.append({"record_idx": idx, "reason": f"invalid denominator_n={denom}"})
        if r.get("unit") not in allowed_units:
            invalid_metadata.append({"record_idx": idx, "reason": f"unknown unit={r.get('unit')}"})

        # Item 2: STRICT unknown source_file check (MUST fail if not in manifest!)
        sf = str(r.get("source_file", ""))
        if sf not in file_hashes:
            unknown_source_files.append({"record_idx": idx, "source_file": sf})
            continue
        if r.get("source_file_sha256") != file_hashes[sf]:
            hash_mismatches.append({"record_idx": idx, "source_file": sf})

        # CI containment check
        if r.get("ci95_lo") is not None or r.get("ci95_hi") is not None:
            if r.get("ci95_lo") is None or r.get("ci95_hi") is None:
                ci_violations.append({"record_idx": idx, "reason": "half-populated CI"})
            else:
                v, lo, hi = float(r["value"]), float(r["ci95_lo"]), float(r["ci95_hi"])
                if not (lo <= v + 1e-5 and v <= hi + 1e-5 and lo <= hi):
                    ci_violations.append({"record_idx": idx, "figure": r["figure"], "val": v, "ci": [lo, hi]})

        # Item 1: Full record-by-record numerical verification (direct OR derived)
        scale = float(r.get("value_scale", 1.0))
        if r.get("derived_formula") is not None:
            formula = str(r["derived_formula"])
            d_inputs = r.get("derived_inputs")
            if not isinstance(d_inputs, list) or len(d_inputs) == 0:
                locator_failures.append({"record_idx": idx, "reason": "derived_formula without derived_inputs"})
                continue
            env: dict[str, float] = {}
            ok_inputs = True
            for inp in d_inputs:
                isf = str(inp.get("source_file", ""))
                iloc = str(inp.get("locator", ""))
                ivar = str(inp.get("var", ""))
                iscale = float(inp.get("scale", 1.0))
                if isf not in file_hashes:
                    unknown_source_files.append({"record_idx": idx, "source_file": isf, "derived_var": ivar})
                    ok_inputs = False
                    break
                try:
                    raw_in = _resolve_locator(root, isf, iloc, cache)
                    env[ivar] = float(raw_in) * iscale
                except Exception as exc:
                    locator_failures.append({"record_idx": idx, "derived_var": ivar, "locator": iloc, "error": str(exc)})
                    ok_inputs = False
                    break
            if not ok_inputs:
                continue
            try:
                expected_val = _safe_eval_formula(formula, env)
            except Exception as exc:
                locator_failures.append({"record_idx": idx, "formula": formula, "error": str(exc)})
                continue
            if abs(expected_val - float(r["value"])) > 1e-4:
                value_mismatches.append({
                    "record_idx": idx, "figure": r["figure"], "condition": r["condition"],
                    "expected": round(expected_val, 6), "actual": float(r["value"]), "formula": formula,
                })
            else:
                derived_verified += 1
        else:
            # Direct locator verification
            loc = str(r.get("source_locator", ""))
            try:
                raw_val = _resolve_locator(root, sf, loc, cache)
                expected_val = float(raw_val) * scale
            except Exception as exc:
                locator_failures.append({"record_idx": idx, "figure": r["figure"], "locator": loc, "error": str(exc)})
                continue
            if abs(expected_val - float(r["value"])) > 1e-4:
                value_mismatches.append({
                    "record_idx": idx, "figure": r["figure"], "condition": r["condition"],
                    "locator": loc, "expected": round(expected_val, 6), "actual": float(r["value"]),
                })
            else:
                direct_verified += 1

        # Verify CI locator whenever CI is present
        if r.get("ci95_lo") is not None and r.get("ci95_hi") is not None:
            ci_loc = r.get("ci_locator")
            if not ci_loc:
                locator_failures.append({"record_idx": idx, "figure": r["figure"], "reason": "CI present without ci_locator"})
            else:
                try:
                    raw_ci = _resolve_locator(root, sf, str(ci_loc), cache)
                    if not isinstance(raw_ci, list) or len(raw_ci) != 2:
                        raise ValueError(f"CI locator did not resolve to 2-element list: {raw_ci}")
                    exp_lo, exp_hi = float(raw_ci[0]) * scale, float(raw_ci[1]) * scale
                    if abs(exp_lo - float(r["ci95_lo"])) > 1e-4 or abs(exp_hi - float(r["ci95_hi"])) > 1e-4:
                        ci_mismatches.append({
                            "record_idx": idx, "figure": r["figure"], "condition": r["condition"],
                            "expected_ci": [round(exp_lo, 6), round(exp_hi, 6)],
                            "actual_ci": [float(r["ci95_lo"]), float(r["ci95_hi"])],
                        })
                    else:
                        ci_verified += 1
                except Exception as exc:
                    locator_failures.append({"record_idx": idx, "figure": r["figure"], "ci_locator": ci_loc, "error": str(exc)})

        # Verify p_value locator whenever p_value is present
        if r.get("p_value") is not None:
            p_loc = r.get("p_locator")
            if not p_loc:
                locator_failures.append({"record_idx": idx, "figure": r["figure"], "reason": "p_value present without p_locator"})
            else:
                try:
                    raw_p = float(_resolve_locator(root, sf, str(p_loc), cache))
                    act_p = float(r["p_value"])
                    tol_p = max(1e-12, abs(raw_p) * 1e-6)
                    if abs(raw_p - act_p) > tol_p:
                        p_mismatches.append({
                            "record_idx": idx, "figure": r["figure"], "condition": r["condition"],
                            "expected_p": raw_p, "actual_p": act_p,
                        })
                    else:
                        p_verified += 1
                except Exception as exc:
                    locator_failures.append({"record_idx": idx, "figure": r["figure"], "p_locator": p_loc, "error": str(exc)})

    expected_figs = {
        "fig2_access_utility", "fig3_shared600_core", "fig4_full_cohort",
        "fig5_controls", "figS1_carebench_msvd", "figS2_mixed_visualfirst", "figS3_risk_routing",
    }
    total_verified = direct_verified + derived_verified
    passed = (
        len(records) > 0
        and total_verified == len(records)
        and len(missing_fields) == 0
        and len(unknown_source_files) == 0
        and len(hash_mismatches) == 0
        and len(duplicate_records) == 0
        and len(invalid_metadata) == 0
        and len(ci_violations) == 0
        and len(locator_failures) == 0
        and len(value_mismatches) == 0
        and len(ci_mismatches) == 0
        and len(p_mismatches) == 0
        and expected_figs.issubset(figures_seen)
    )
    return {
        "passed": passed,
        "total_records": len(records),
        "verified_records_total": total_verified,
        "direct_records_verified": direct_verified,
        "derived_records_verified": derived_verified,
        "ci_intervals_verified": ci_verified,
        "p_values_verified": p_verified,
        "coverage_pct": round(100.0 * total_verified / max(1, len(records)), 2),
        "figures_covered": sorted(figures_seen),
        "missing_fields": missing_fields,
        "unknown_source_files": unknown_source_files,
        "hash_mismatches": hash_mismatches,
        "duplicate_records": duplicate_records,
        "invalid_metadata": invalid_metadata,
        "ci_violations": ci_violations,
        "locator_failures": locator_failures,
        "value_mismatches": value_mismatches,
        "ci_mismatches": ci_mismatches,
        "p_mismatches": p_mismatches,
    }


def _extract_horiz_errorbars(ax: plt.Axes) -> list[tuple[float, float, float]]:
    """Return list of (y, x_lo, x_hi) for all horizontal errorbar segments in ax.collections."""
    segs: list[tuple[float, float, float]] = []
    for coll in ax.collections:
        if isinstance(coll, LineCollection):
            for seg in coll.get_segments():
                if len(seg) == 2:
                    (x0, y0), (x1, y1) = seg[0], seg[1]
                    if abs(y0 - y1) < 1e-6 and abs(x1 - x0) > 1e-6:
                        segs.append((round(float(y0), 4), round(float(min(x0, x1)), 4), round(float(max(x0, x1)), 4)))
    return segs


def _extract_vert_errorbars(ax: plt.Axes) -> list[tuple[float, float, float]]:
    """Return list of (x, y_lo, y_hi) for all vertical errorbar segments in ax.collections."""
    segs: list[tuple[float, float, float]] = []
    for coll in ax.collections:
        if isinstance(coll, LineCollection):
            for seg in coll.get_segments():
                if len(seg) == 2:
                    (x0, y0), (x1, y1) = seg[0], seg[1]
                    if abs(x0 - x1) < 1e-6 and abs(y1 - y0) > 1e-6:
                        segs.append((round(float(x0), 4), round(float(min(y0, y1)), 4), round(float(max(y0, y1)), 4)))
    return segs


def _has_close_interval(segs: list[tuple[float, float, float]], lo: float, hi: float, tol: float = 0.03) -> bool:
    return any(abs(s[1] - lo) <= tol and abs(s[2] - hi) <= tol for s in segs)


def audit_live_artists_and_pdfs(root: Path) -> dict[str, Any]:
    """Items 3 & 5: Directly inspect live Matplotlib artists from generate_publication_figures
    AND verify exact on-disk PDF correspondence & rendered font sizes via PyMuPDF."""
    import generate_publication_figures as gpf

    res = gpf.generate_all(root, save_files=False, return_figs=True)
    figs = res[1] if isinstance(res, tuple) else res.captured_figs
    checks: list[dict[str, Any]] = []

    # --- Fig. 1: Live Text fontsizes >= 7.0 pt, real AnnotationBbox frames, Separate sources ---
    f1 = figs["fig1_framework"]
    ax1 = f1.axes[0]
    f1_texts = [(t.get_text().replace("\n", " "), round(float(t.get_fontsize()), 2)) for t in ax1.texts if t.get_text().strip()]
    f1_below_7 = [item for item in f1_texts if item[1] < 7.0]
    f1_above_8 = [item for item in f1_texts if item[1] > 8.0]
    f1_frames = [a for a in ax1.artists if isinstance(a, AnnotationBbox)]
    f1_joined = " | ".join(t[0] for t in f1_texts)
    checks.append({
        "check": "Live_Fig1_all_labels_7_to_8pt_and_real_frames",
        "passed": (
            len(f1_texts) >= 20
            and len(f1_below_7) == 0
            and len(f1_above_8) == 0
            and len(f1_frames) == 2
            and "Separate" in f1_joined
            and "Disjoint" not in f1_joined
        ),
        "details": {
            "text_artist_count": len(f1_texts),
            "min_fontsize_pt": min(t[1] for t in f1_texts),
            "max_fontsize_pt": max(t[1] for t in f1_texts),
            "below_7pt": f1_below_7,
            "above_8pt": f1_above_8,
            "image_frames_count": len(f1_frames),
        },
    })

    # --- Fig. 2: Live Line2D + errorbar segments ---
    f2 = figs["fig2_access_utility"]
    ax2a, ax2b, ax2c = f2.axes[0], f2.axes[1], f2.axes[2]
    eb2b = _extract_vert_errorbars(ax2b)
    eb2c = _extract_horiz_errorbars(ax2c)
    checks.append({
        "check": "Live_Fig2_errorbars_and_access_curves",
        "passed": (
            len(eb2b) == 10
            and len(eb2c) == 5
            and _has_close_interval(eb2c, 0.45, 2.36)
            and _has_close_interval(eb2c, -2.94, -0.18)
            and _has_close_interval(eb2c, 1.83, 4.06)
        ),
        "details": {"panel_b_vert_eb_count": len(eb2b), "panel_c_horiz_eb_count": len(eb2c)},
    })

    # --- Fig. 3: Live errorbars, strict stars in panel (b), exact Rectangle widths in panel (c) ---
    f3 = figs["fig3_shared600_core"]
    ax3a, ax3b, ax3c = f3.axes[0], f3.axes[1], f3.axes[2]
    eb3a = _extract_horiz_errorbars(ax3a)
    eb3b = _extract_horiz_errorbars(ax3b)
    t3b = [t.get_text().strip() for t in ax3b.texts if t.get_text().strip()]
    bars3c = sorted(round(float(p.get_width()), 2) for p in ax3c.patches if isinstance(p, Rectangle) and abs(p.get_width()) > 0.1)
    expected_stars = ["+29.17***", "+15.00***", "+7.17***", "+1.67**", "+0.67"]
    checks.append({
        "check": "Live_Fig3_errorbars_strict_stars_and_bars",
        "passed": (
            len(eb3a) == 10
            and len(eb3b) >= 5
            and _has_close_interval(eb3a, 6.51, 13.97)
            and _has_close_interval(eb3a, -22.32, -15.24)
            and _has_close_interval(eb3a, -2.35, -0.16)
            and _has_close_interval(eb3b, 25.12, 33.28)
            and _has_close_interval(eb3b, 11.56, 18.50)
            and _has_close_interval(eb3b, 4.74, 9.67)
            and _has_close_interval(eb3b, 0.52, 2.98)
            and _has_close_interval(eb3b, -0.84, 2.16)
            and all(s in t3b for s in expected_stars)
            and not any("+0.67*" in s for s in t3b)
            and bars3c == [-120.0, -33.0, 6.0, 94.0]
        ),
        "details": {"eb3a_count": len(eb3a), "eb3b_segments_count": len(eb3b), "panel_b_texts": t3b, "panel_c_bar_widths": bars3c},
    })

    # --- Fig. 4: Live errorbars, panel (b) clean 2-series design (0 hlines, separate labels, outside legend,
    # formal title, explicit Modern-4 exclusion), and panel (c) arrow +6.18 vs paired +5.61 ---
    f4 = figs["fig4_full_cohort"]
    f4.canvas.draw()
    ax4a, ax4b, ax4c = f4.axes[0], f4.axes[1], f4.axes[2]
    eb4a = _extract_horiz_errorbars(ax4a)
    eb4b = _extract_horiz_errorbars(ax4b)
    t4b = [t.get_text().strip() for t in ax4b.texts if t.get_text().strip()]
    title4b = ax4b.get_title()
    leg4b = ax4b.get_legend()
    leg4b_outside = leg4b is not None and leg4b.get_window_extent().y0 >= ax4b.get_window_extent().y1 - 1.0
    no_slash_4b = not any("/" in s for s in t4b)
    has_not_in_mod4 = any("Not in Modern-4 subset" in s for s in t4b)
    has_sep_pcts = all(tok in t4b for tok in ["44.91%", "14.70%", "18.19%", "3.91%", "5.54%", "1.23%", "1.65%", "0.62%", "1.12%"])
    lines4c = [([round(float(v), 2) for v in ln.get_xdata()], [round(float(v), 2) for v in ln.get_ydata()]) for ln in ax4c.lines]
    ann4c = [a for a in ax4c.texts if isinstance(a, Annotation)]
    arrow_ys = [(round(float(min(a.xyann[1], a.xy[1])), 2), round(float(max(a.xyann[1], a.xy[1])), 2)) for a in ann4c if a.arrowprops]
    t4c = [t.get_text().strip() for t in ax4c.texts if t.get_text().strip()]
    has_neg_arrow = any(abs(y0 - 85.52) < 0.02 and abs(y1 - 91.70) < 0.02 for y0, y1 in arrow_ys)
    has_618_label = any("+6.18 pp" in s and "Raw NEG" in s for s in t4c)
    has_561_callout = any("+5.61 pp" in s and "+4.52" in s and "+6.72" in s for s in t4c)
    checks.append({
        "check": "Live_Fig4_errorbars_panel_b_redesign_and_panel_c_arrow_6.18_vs_paired_5.61",
        "passed": (
            len(eb4a) == 5
            and len(eb4b) == 9
            and leg4b_outside
            and "A0-ok" not in title4b
            and "correct" in title4b
            and no_slash_4b
            and has_not_in_mod4
            and has_sep_pcts
            and _has_close_interval(eb4a, -18.46, -15.21)
            and _has_close_interval(eb4a, -9.79, -7.55)
            and _has_close_interval(eb4a, -3.79, -2.38)
            and _has_close_interval(eb4b, 41.62, 48.20)
            and _has_close_interval(eb4b, 0.20, 1.22)
            and _has_close_interval(eb4b, 0.66, 1.62)
            and ([0.0, 1.0], [94.75, 91.70]) in lines4c
            and ([0.0, 1.0], [94.18, 85.52]) in lines4c
            and has_neg_arrow
            and has_618_label
            and has_561_callout
        ),
        "details": {
            "eb4a_count": len(eb4a), "eb4b_exact_count": len(eb4b),
            "title4b": title4b, "no_slash_4b": no_slash_4b,
            "has_not_in_mod4": has_not_in_mod4, "has_sep_pcts": has_sep_pcts,
            "arrow_ys": arrow_ys, "panel_c_texts": t4c,
        },
    })

    # --- Fig. 5: Panel (a) MUST have 3 live horizontal errorbars (incl. GEN_LETTER [-11.41, -4.84]) ---
    f5 = figs["fig5_controls"]
    ax5a, ax5b = f5.axes[0], f5.axes[1]
    eb5a = _extract_horiz_errorbars(ax5a)
    eb5b = _extract_horiz_errorbars(ax5b)
    checks.append({
        "check": "Live_Fig5_all_3_interface_errorbars_and_5_perm_errorbars",
        "passed": (
            len(eb5a) == 3
            and _has_close_interval(eb5a, -11.41, -4.84)
            and _has_close_interval(eb5a, -8.97, -3.02)
            and _has_close_interval(eb5a, -7.90, -2.33)
            and len(eb5b) == 5
            and _has_close_interval(eb5b, -23.42, -15.89)
        ),
        "details": {"eb5a": eb5a, "eb5b": eb5b},
    })

    # --- Fig. S1: Live CaReBench R-Short Video-LLaMA coordinates (51.46 / 53.00 / 53.71) + dynamic text ---
    fs1 = figs["figS1_carebench_msvd"]
    ax_s1a = fs1.axes[0]
    ys_s1a = [[round(float(v), 2) for v in ln.get_ydata()] for ln in ax_s1a.lines if len(ln.get_ydata()) == 5]
    leg_s1a = " | ".join(t.get_text().strip() for t in ax_s1a.get_legend().get_texts()) if ax_s1a.get_legend() else ""
    t_s1a = " | ".join(t.get_text().strip() for t in ax_s1a.texts if t.get_text().strip()) + " | " + leg_s1a
    checks.append({
        "check": "Live_FigS1a_CaReBench_RShort_synced_51.46_53.00_and_dynamic_note",
        "passed": (
            any(len(y) == 5 and abs(y[2] - 51.46) < 0.02 and abs(y[3] - 53.00) < 0.02 and abs(y[4] - 53.71) < 0.02 for y in ys_s1a)
            and "14.7w" in t_s1a
            and "232.4w" in t_s1a
            and "63.5" in t_s1a
        ),
        "details": {"series_ys": ys_s1a, "texts": t_s1a},
    })

    # --- Fig. S2: Panel (a) 0 cross-model connecting lines; Panel (b) live DiD errorbars + dynamic 242 chars ---
    fs2 = figs["figS2_mixed_visualfirst"]
    ax_s2a, ax_s2b = fs2.axes[0], fs2.axes[1]
    cross_model_lines = [
        ln for ln in ax_s2a.lines
        if ln.get_linestyle() not in ("None", "") and len(ln.get_xdata()) >= 2 and (max(ln.get_xdata()) - min(ln.get_xdata())) > 0.3
    ]
    eb_s2b = _extract_horiz_errorbars(ax_s2b)
    t_s2b = " | ".join(t.get_text().strip() for t in ax_s2b.texts if t.get_text().strip())
    checks.append({
        "check": "Live_FigS2_no_cross_model_lines_and_dynamic_VF_probe",
        "passed": (
            len(cross_model_lines) == 0
            and len(eb_s2b) == 2
            and _has_close_interval(eb_s2b, 2.36, 9.09)
            and _has_close_interval(eb_s2b, -1.71, 3.98)
            and "242 chars" in t_s2b
            and "27w vs. 42w" in t_s2b
        ),
        "details": {"cross_model_lines": len(cross_model_lines), "eb_s2b": eb_s2b},
    })

    # --- Fig. S3: Panel (a) dynamic n+ set & max AUPRC; live AUROC & routing points ---
    fs3 = figs["figS3_risk_routing"]
    ax_s3a, ax_s3b = fs3.axes[0], fs3.axes[1]
    t_s3a = " | ".join(t.get_text().strip() for t in ax_s3a.texts if t.get_text().strip())
    t_s3b = " | ".join(t.get_text().strip() for t in ax_s3b.texts if t.get_text().strip())
    checks.append({
        "check": "Live_FigS3_dynamic_nplus_max_ap_and_offline_replay",
        "passed": (
            "0.066" in t_s3a
            and "2,5,14,19" in t_s3a
            and "1.90" in t_s3b
            and "Offline replay" in t_s3b
        ),
        "details": {"panel_a_texts": t_s3a, "panel_b_texts": t_s3b},
    })

    # Close all live figures to free memory
    for fig in figs.values():
        plt.close(fig)

    # --- On-disk PDF correspondence & PyMuPDF rendered verification across all 8 figures ---
    expected_pdf_tokens = {
        "fig1_framework": ["Separate", "Video-LLaMA", "Rescues"],
        "fig2_access_utility": ["99.6%", "+1.40", "+2.93"],
        "fig3_shared600_core": ["+10.17", "+29.17***", "+1.67**", "+94"],
        "fig4_full_cohort": ["+6.18 pp", "+5.61 pp", "91.70%", "85.52%"],
        "fig5_controls": ["-8.00 pp [-11.41, -4.84]", "-19.58 pp", "0/4,800"],
        "figS1_carebench_msvd": ["14.7w", "232.4w", "63.5", "151.94"],
        "figS2_mixed_visualfirst": ["242 chars", "27w vs. 42w", "+5.67 pp"],
        "figS3_risk_routing": ["0.066", "1.90", "Offline replay"],
    }
    math_subscripts_exempt = {"ctrl", "conf", "nat", "gap"}
    disk_checks = []
    for stem, toks in expected_pdf_tokens.items():
        p_fig = root / "figures" / f"{stem}.pdf"
        p_lat = root / "latex" / "figures" / f"{stem}.pdf"
        if not p_fig.exists() or not p_lat.exists():
            disk_checks.append({"figure": stem, "passed": False, "reason": "missing PDF on disk"})
            continue
        sha_match = sha256_file(p_fig) == sha256_file(p_lat)
        doc = pymupdf.open(p_fig)
        txt = "\n".join(pg.get_text("text") for pg in doc)
        unwrapped = re.sub(r"\s+", " ", txt)
        missing_toks = [tk for tk in toks if tk not in unwrapped and tk not in txt]
        min_word_pt = None
        if stem == "fig1_framework":
            word_pts = []
            for pg in doc:
                for blk in pg.get_text("dict").get("blocks", []):
                    for ln in blk.get("lines", []):
                        for sp in ln.get("spans", []):
                            stxt = sp.get("text", "").strip()
                            if len(stxt) >= 4 and re.search(r"[A-Za-z]", stxt) and stxt not in math_subscripts_exempt:
                                word_pts.append(round(float(sp.get("size", 0.0)), 2))
            min_word_pt = min(word_pts) if word_pts else 0.0
        doc.close()
        ok_disk = sha_match and len(missing_toks) == 0 and (min_word_pt is None or min_word_pt >= 6.95)
        disk_checks.append({
            "figure": stem,
            "sha256_match_figures_vs_latex": sha_match,
            "missing_tokens": missing_toks,
            "min_rendered_word_pt": min_word_pt,
            "passed": ok_disk,
        })

    return {
        "passed": all(c["passed"] for c in checks) and all(d["passed"] for d in disk_checks),
        "live_artist_checks": checks,
        "on_disk_pdf_checks": disk_checks,
    }


def audit_plot_geometry_snapshot(root: Path) -> dict[str, Any]:
    snap = json.loads((root / "audit" / "FIGURE_PLOT_GEOMETRY_SNAPSHOT.json").read_text(encoding="utf-8"))
    figs = snap["figures"]
    checks: list[dict[str, Any]] = []

    f4_list = figs["fig4_full_cohort"]
    f4c = next(x for x in f4_list if x.get("panel") == "c")
    raw_neg_diff = round(f4c["qwen35_27b"]["NEG_pct"] - f4c["qwen35_9b"]["NEG_pct"], 2)
    raw_a0_diff = round(f4c["qwen35_27b"]["A0_pct"] - f4c["qwen35_9b"]["A0_pct"], 2)
    paired_diff = round(f4c["qwen35_27b"]["delta_conf_pp"] - f4c["qwen35_9b"]["delta_conf_pp"], 2)
    arrow = f4c["arrow_between_91_70_and_85_52"]
    callout = f4c["callout_paired_interaction"]
    checks.append({
        "check": "Snapshot_Fig4c_raw_NEG_gap_is_6.18_not_5.61",
        "passed": (
            abs(raw_neg_diff - 6.18) < 0.015
            and abs(raw_a0_diff - 0.57) < 0.015
            and abs(paired_diff - 5.61) < 0.015
            and abs(arrow["label_value_pp"] - 6.18) < 0.01
            and arrow["semantic_type"] == "raw_NEG_accuracy_gap"
            and abs(callout["value_pp"] - 5.61) < 0.01
            and abs(callout["ci_lo_pp"] - 4.52) < 0.02
            and abs(callout["ci_hi_pp"] - 6.72) < 0.02
        ),
    })

    f5a = figs["fig5_controls"]
    gen_row = next(r for r in f5a if r["name"] == "GEN_LETTER")
    checks.append({
        "check": "Snapshot_Fig5a_unified_errorbar_GEN_LETTER_CI",
        "passed": (
            len(f5a) == 3
            and all(row["artist"] == "errorbar" for row in f5a)
            and abs(gen_row["x"] - (-8.00)) < 0.01
            and abs(gen_row["lo"] - (-11.41)) < 0.02
            and abs(gen_row["hi"] - (-4.84)) < 0.02
        ),
    })

    f3 = figs["fig3_shared600_core"]
    f3_order = [r["model"] for r in sorted(f3, key=lambda z: z["y"])]
    f4_order = [r["model"] for r in sorted([x for x in f4_list if x.get("panel") == "a"], key=lambda z: z["y"])]
    checks.append({
        "check": "Snapshot_Fig3_Fig4_unified_model_order",
        "passed": f3_order == f4_order and len(f3_order) == 5,
    })

    f1 = figs["fig1_framework"][0]
    checks.append({
        "check": "Snapshot_Fig1_separate_sources_and_real_frames",
        "passed": len(f1.get("separate_source_boxes", [])) == 2 and len(f1.get("real_frames", [])) == 2,
    })
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def audit_latex_and_pdfs(root: Path) -> dict[str, Any]:
    latex_dir = root / "latex"
    main_pdf = root / "UARCap_Manuscript_v2.2.1_Publication.pdf"
    supp_pdf = root / "Supplementary_Materials_v2.2.1.pdf"
    over_pdf = root / "FIGURE_DESIGN_OVERVIEW_v2.2.1.pdf"

    log_audit = {}
    for stem in ["UARCap_Manuscript_v2.2.1", "Supplementary_Materials_v2.2.1", "FIGURE_DESIGN_OVERVIEW_v2.2.1"]:
        log_txt = (latex_dir / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
        overfull = re.findall(r"Overfull \\hbox.*", log_txt)
        undef_ref = re.findall(r"LaTeX Warning: Reference .* undefined", log_txt)
        undef_cite = re.findall(r"LaTeX Warning: Citation .* undefined", log_txt)
        log_audit[stem] = {
            "overfull_hbox_count": len(overfull),
            "overfull_samples": overfull[:5],
            "undefined_refs": len(undef_ref),
            "undefined_cites": len(undef_cite),
            "passed": len(overfull) == 0 and len(undef_ref) == 0 and len(undef_cite) == 0,
        }

    main_tex = (latex_dir / "UARCap_Manuscript_v2.2.1.tex").read_text(encoding="utf-8")
    supp_tex = (latex_dir / "Supplementary_Materials_v2.2.1.tex").read_text(encoding="utf-8")
    resizebox_main = len(re.findall(r"\\resizebox", main_tex))
    resizebox_supp = len(re.findall(r"\\resizebox", supp_tex))

    bib_txt = (latex_dir / "REFERENCES_VERIFIED_v2.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    bbl_txt = (latex_dir / "UARCap_Manuscript_v2.2.1.bbl").read_text(encoding="utf-8")
    bbl_keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bbl_txt))
    uncited_keys = sorted(bib_keys - bbl_keys)

    pdf_stats = {}
    for label, p in [("main", main_pdf), ("supplement", supp_pdf), ("overview", over_pdf)]:
        doc = pymupdf.open(p)
        type3 = []
        non_script_sizes = []
        full_text_pages = []
        for pno, page in enumerate(doc, 1):
            for f in page.get_fonts(full=True):
                if f[2] == "Type3":
                    type3.append({"page": pno, "font": f[3]})
            full_text_pages.append(page.get_text("text"))
            d = page.get_text("dict")
            for b in d.get("blocks", []):
                for line in b.get("lines", []):
                    for sp in line.get("spans", []):
                        txt = sp.get("text", "").strip()
                        sz = float(sp.get("size", 0.0))
                        if len(txt) >= 4 and re.search(r"[A-Za-z]", txt):
                            non_script_sizes.append((round(sz, 2), pno, txt[:30]))
        non_script_sizes.sort(key=lambda x: x[0])
        min_text_pt = non_script_sizes[0][0] if non_script_sizes else 0.0
        below_6_3 = [x for x in non_script_sizes if x[0] < 6.3]
        pdf_stats[label] = {
            "pages": len(doc),
            "size_kb": round(p.stat().st_size / 1024.0, 1),
            "type3_fonts": len(type3),
            "min_word_span_pt": min_text_pt,
            "smallest_5_word_spans": non_script_sizes[:5],
            "word_spans_below_6_3pt_count": len(below_6_3),
            "full_text": "\n".join(full_text_pages),
        }
        doc.close()

    main_text = pdf_stats["main"]["full_text"]
    supp_text = pdf_stats["supplement"]["full_text"]
    main_unwrapped = re.sub(r"-\n", "-", main_text).replace("\n", " ")
    supp_unwrapped = re.sub(r"-\n", "-", supp_text).replace("\n", " ")

    required_main_tokens = [
        "6.18", "5.61", "4.52", "6.72", "11.41", "4.84",
        "10.17", "19.00", "29.17", "62,341", "2,783", "8.68",
        "0.583", "0.605", "55.25%", "antigravity/uarcap-v2.2.1-final-submission",
        "pointwise cluster-bootstrap", "Holm-4 CGM Wald", "prompt-leakage-audited",
        "source-ID-disjoint", "recompute_n4_gen_letter_cgm.py",
    ]
    required_supp_tokens = [
        "51.46", "53.00", "4.52", "6.72", "11.41", "4.84",
        "Table S4.1a", "Table S4.1b", "Table S4.3a", "Table S4.3b",
        "Table S5.1a", "Table S5.1b", "Table S7.1a", "Table S7.1b",
        "source-ID-disjoint", "v2.2.1",
    ]
    forbidden_tokens = ["ScienceDirect", "Elsevier B.V.", "`"]
    forbidden_main_only = ["98.63%", "81.57%", "46.39%", "leakage-free", "Leakage-free", "strictly disjoint", "leak-free"]

    missing_main = [t for t in required_main_tokens if t not in main_unwrapped and t not in main_text]
    missing_supp = [t for t in required_supp_tokens if t not in supp_unwrapped and t not in supp_text]
    found_forbidden_main = [t for t in forbidden_tokens + forbidden_main_only if t in main_unwrapped or t in main_text]
    found_forbidden_supp = [t for t in forbidden_tokens if t in supp_unwrapped or t in supp_text]

    md_ok = (root / "UARCap_Manuscript_v2.2.1.md").exists() and (root / "UARCap_Manuscript_v2.2.1.md").stat().st_size > 10000
    docx_ok = (root / "UARCap_Manuscript_v2.2.1.docx").exists() and (root / "UARCap_Manuscript_v2.2.1.docx").stat().st_size > 10000

    for k in pdf_stats:
        del pdf_stats[k]["full_text"]

    all_logs_ok = all(v["passed"] for v in log_audit.values())
    all_fonts_ok = all(v["type3_fonts"] == 0 for v in pdf_stats.values())
    cross_doc_ok = (
        len(missing_main) == 0
        and len(missing_supp) == 0
        and len(found_forbidden_main) == 0
        and len(found_forbidden_supp) == 0
        and resizebox_main == 0
        and resizebox_supp == 0
        and len(uncited_keys) == 0
        and md_ok
        and docx_ok
    )

    return {
        "passed": all_logs_ok and all_fonts_ok and cross_doc_ok,
        "latex_logs": log_audit,
        "resizebox_count": {"main_tex": resizebox_main, "supp_tex": resizebox_supp},
        "bibtex_audit": {
            "total_bib_entries": len(bib_keys),
            "compiled_bbl_entries": len(bbl_keys),
            "uncited_entries": uncited_keys,
        },
        "synced_md_docx": {"md_exists": md_ok, "docx_exists": docx_ok},
        "pdf_metrics": pdf_stats,
        "cross_document_consistency": {
            "missing_main_tokens": missing_main,
            "missing_supp_tokens": missing_supp,
            "forbidden_in_main": found_forbidden_main,
            "forbidden_in_supp": found_forbidden_supp,
        },
    }


def render_previews_and_contact_sheet(root: Path) -> dict[str, Any]:
    prev_dir = root / "preview_pages"
    prev_dir.mkdir(parents=True, exist_ok=True)
    for old in prev_dir.glob("*.png"):
        old.unlink()
    main_pdf = root / "UARCap_Manuscript_v2.2.1_Publication.pdf"
    supp_pdf = root / "Supplementary_Materials_v2.2.1.pdf"

    rendered_main = []
    doc_m = pymupdf.open(main_pdf)
    for i, page in enumerate(doc_m, 1):
        pix = page.get_pixmap(dpi=180, alpha=False)
        out = prev_dir / f"main_p{i:02d}.png"
        pix.save(str(out))
        rendered_main.append(out)
    doc_m.close()

    rendered_supp = []
    doc_s = pymupdf.open(supp_pdf)
    for i, page in enumerate(doc_s, 1):
        pix = page.get_pixmap(dpi=180, alpha=False)
        out = prev_dir / f"supp_p{i:02d}.png"
        pix.save(str(out))
        rendered_supp.append(out)
    doc_s.close()

    thumbs = [Image.open(p).convert("RGB") for p in rendered_main]
    tw, th = 560, int(560 * (thumbs[0].height / thumbs[0].width))
    cols = 4
    rows = math.ceil(len(thumbs) / cols)
    pad = 24
    header_h = 68
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, header_h + rows * th + (rows + 1) * pad), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 22), f"UARCap v2.2.1 Publication Manuscript — All {len(thumbs)} Pages Preview Contact Sheet", fill=(20, 28, 38))
    for idx, im in enumerate(thumbs):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = header_h + pad + r * (th + pad)
        im_r = im.resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im_r, (x, y))
        draw.rectangle([x - 1, y - 1, x + tw, y + th], outline=(160, 170, 185), width=2)
        draw.text((x + 8, y + th + 4), f"Page {idx + 1}", fill=(45, 55, 70))

    sheet_path = root / "PAPER_PREVIEW_CONTACT_SHEET_v2.2.1.png"
    canvas.save(sheet_path)
    return {
        "main_pages_rendered": len(rendered_main),
        "supp_pages_rendered": len(rendered_supp),
        "contact_sheet": str(sheet_path.relative_to(root)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deep UARCap v2.2.1 provenance, live-artist, and document audit.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    root = args.root.resolve()

    report = {
        "schema": "uarcap_v2_2_1.figure_semantic_audit.v2",
        "portability_audit": check_portability(root / "scripts"),
        "evidence_hash_audit": verify_evidence_hashes(root / "evidence_inputs"),
        "gen_letter_recomputation_audit": verify_gen_letter_recomputation(root),
        "provenance_semantic_audit": audit_provenance_records(root),
        "live_artist_and_pdf_audit": audit_live_artists_and_pdfs(root),
        "plot_geometry_snapshot_audit": audit_plot_geometry_snapshot(root),
        "latex_pdf_typography_audit": audit_latex_and_pdfs(root),
        "rendered_previews": render_previews_and_contact_sheet(root),
    }
    sections = [
        "portability_audit",
        "evidence_hash_audit",
        "gen_letter_recomputation_audit",
        "provenance_semantic_audit",
        "live_artist_and_pdf_audit",
        "plot_geometry_snapshot_audit",
        "latex_pdf_typography_audit",
    ]
    report["overall_pass"] = all(report[k]["passed"] for k in sections)

    out_path = root / "audit" / "FIGURE_SEMANTIC_AUDIT.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Audit complete -> {out_path} | overall_pass={report['overall_pass']}")
    for k in sections:
        print(f"  - {k}: {'PASS' if report[k]['passed'] else 'FAIL'}")
    p_aud = report["provenance_semantic_audit"]
    print(
        f"  - provenance_coverage: {p_aud['verified_records_total']}/{p_aud['total_records']} "
        f"({p_aud['coverage_pct']}%; direct={p_aud['direct_records_verified']}, derived={p_aud['derived_records_verified']}, "
        f"CIs={p_aud['ci_intervals_verified']}, p_vals={p_aud['p_values_verified']})"
    )
    if not report["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
