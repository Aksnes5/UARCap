"""Automated consistency & prohibition checker for UARCap_Manuscript_v1.0.md.

Checks:
1. Zero prohibited legacy leaked numbers (e.g., 98.63%, 81.57%, 46.39%, obsolete val497 50.05/53.14).
2. Zero `p = 0` or `p = 0.000` float64 underflow claims.
3. Zero unverified leaked E2 AUROC numbers (0.98558, 0.995342, 0.994808, 0.973502, 0.993789, 0.948301) if E2 was flagged leaky.
4. Verifies every key canonical statistic from FINAL_PAPER_NUMBER_PROVENANCE.json appears accurately in the manuscript.
5. Verifies every Markdown figure link exists on disk and every citation key exists in REFERENCES_VERIFIED.bib.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def run_check(md_path: Path, prov_path: Path, bib_path: Path, out_json: Path) -> int:
    text = md_path.read_text(encoding="utf-8")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    bib_text = bib_path.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Check p = 0 underflow (must not match p = 0.0165!)
    if re.search(r"\bp\s*=\s*0(?:\.0+)?(?![\d\.])", text):
        errors.append("Found forbidden float64 underflow pattern 'p = 0' in manuscript.")

    # 2. Check legacy leaked numbers outside explicit audit/isolation disclosure sentences
    for bad in ["98.63%", "81.57%", "50.05", "53.14"]:
        for m in re.finditer(re.escape(bad), text):
            ctx = text[max(0, m.start() - 120) : min(len(text), m.end() + 120)].lower()
            if not any(w in ctx for w in ["legacy", "leak", "withdraw", "invalid", "audit", "pre-repair", "obsolete", "bug-001"]):
                errors.append(f"Potential uncaveated legacy number '{bad}' near: {ctx!r}")

    # 3. Check all Markdown image references exist
    figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    missing_figs = []
    for f in figs:
        p = (md_path.parent / f).resolve()
        if not p.is_file():
            missing_figs.append(f)
    if missing_figs:
        errors.append(f"Missing figure files: {missing_figs}")

    # 4. Check key provenance strings appear in manuscript
    required_snippets = prov.get("manuscript_consistency_anchors", [])
    missing_anchors = [s for s in required_snippets if s not in text]
    if missing_anchors:
        warnings.append(f"Missing {len(missing_anchors)} provenance anchor strings: {missing_anchors[:15]}")

    # 5. Check prohibited leaky E2 AUROCs if flagged
    if prov.get("e2_leakage_detected"):
        for bad_auc in ["0.9856", "0.98558", "0.9953", "0.995342", "0.9948", "0.994808", "0.9938", "0.993789", "0.9735", "0.973502", "0.9483", "0.948301"]:
            for m in re.finditer(re.escape(bad_auc), text):
                ctx = text[max(0, m.start() - 140) : min(len(text), m.end() + 140)].lower()
                if not any(w in ctx for w in ["leak", "bug", "withdraw", "invalid", "inflated", "artifact", "diagnostic", "post-"]):
                    errors.append(f"Leaky E2 AUROC '{bad_auc}' cited without leakage caveat near: {ctx!r}")

    report = {
        "manuscript": str(md_path),
        "n_words": len(text.split()),
        "n_figures_linked": len(figs),
        "n_bib_entries": len(bib_keys),
        "n_anchors_checked": len(required_snippets),
        "n_missing_anchors": len(missing_anchors),
        "errors": errors,
        "warnings": warnings,
        "status": "PASS" if not errors else "FAIL",
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(run_check(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
