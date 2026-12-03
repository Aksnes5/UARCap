"""Automated v2.0 consistency, prohibition, and anchor checker for UARCap_Manuscript_v2.0.md."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

V2 = Path(r"D:\Antigravity\UARCap_V2_Submission")
MD = V2 / r"manuscript\UARCap_Manuscript_v2.0.md"
SUPP = V2 / r"manuscript\Supplementary_Materials_v2.0.md"
BIB = V2 / r"manuscript\REFERENCES_VERIFIED_v2.bib"
HL = V2 / r"submission_materials\HIGHLIGHTS_v2.md"
OUT = V2 / r"audit\V2_CONSISTENCY_CHECK.json"


def main() -> int:
    text = MD.read_text(encoding="utf-8")
    body = text.split("## References")[0]
    supp_text = SUPP.read_text(encoding="utf-8")
    bib_text = BIB.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Zero p=0 underflow
    if re.search(r"\bp\s*=\s*0(?:\.0+)?(?![\d\.])", text):
        errors.append("Found float64 underflow pattern 'p = 0' in manuscript.")

    # 2. Zero overturned 0/600 action match claim or Horvitz-Thompson population claim in main manuscript
    if re.search(r"0/600[^.\n]{0,40}action", body, re.I):
        errors.append("Found overturned '0/600 action' claim in main text.")
    if re.search(r"Horvitz", body, re.I):
        errors.append("Found Horvitz-Thompson population claim in main text.")

    # 3. Zero uncaveated legacy numbers
    for bad in ["98.63%", "81.57%", "50.05", "53.14"]:
        if bad in body:
            errors.append(f"Found legacy leaked number '{bad}' in main text.")

    # 4. Zero leaky server E2 AUROCs in main text
    for bad_auc in ["0.9856", "0.98558", "0.9953", "0.995342", "0.9948", "0.994808", "0.9735", "0.973502"]:
        if bad_auc in body:
            errors.append(f"Found quarantined leaky E2 AUROC '{bad_auc}' in main text.")

    # 5. Zero internal bug / experiment codes in main prose (excl. Declarations branch/file names)
    prose_only = body.split("## Declarations")[0]
    for pat in [r"BUG-\d+", r"IR-\d+", r"\bP0\b", r"\bE[1-4]\b", r"\bN[245]\b"]:
        hits = re.findall(pat, prose_only)
        if hits:
            errors.append(f"Internal code pattern {pat} found in main prose: {hits[:5]}")

    # 6. All linked figures exist (main + supp)
    main_figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    supp_figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", supp_text)
    for f in main_figs:
        if not (MD.parent / f).resolve().is_file():
            errors.append(f"Missing main figure: {f}")
    for f in supp_figs:
        if not (SUPP.parent / f).resolve().is_file():
            errors.append(f"Missing supplementary figure: {f}")

    # 7. Canonical v2.0 anchor strings
    anchors = [
        "1,091,712", "99.4%–99.6%", "+1.40", "−1.54", "0.0165",
        "+10.17", "−19.00", "−15.83", "+29.17", "2.42×10⁻⁴³",
        "89/600", "5/600", "93/600", "507", "+8.68",
        "1,623/2,783", "1,160",
        "−14.83", "−8.00", "−2.00", "−1.83", "+15.00", "+7.17", "+1.67", "+0.67",
        "62,341", "94.83%", "94.75%", "94.18%", "83.58%", "39.06%",
        "−1.94", "−3.05", "−8.66", "−15.38", "−16.78",
        "+5.61", "9.11×10⁻²⁴", "621.61", "0.62%", "44.91%", "8.29%", "2.65%",
        "−6.00", "−5.00", "−19.58", "50.00%", "69.33%",
        "VisualTrust", "5,063", "DEAR", "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8",
    ]
    missing_anchors = [a for a in anchors if a not in text]
    if missing_anchors:
        errors.append(f"Missing {len(missing_anchors)} canonical v2.0 anchors: {missing_anchors}")

    # 8. Highlights <= 85 chars check
    hl_bullets = [ln[2:].strip() for ln in HL.read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
    over_hl = [(b, len(b)) for b in hl_bullets if len(b) > 85]
    if over_hl:
        warnings.append(f"Highlights exceeding 85 chars: {over_hl}")

    m_ab = re.search(r"## Abstract\s*\n\n(.*?)\n\n\*\*Keywords", text, re.S)
    report = {
        "schema": "uarcap_v2.consistency_check.v1",
        "manuscript": str(MD),
        "abstract_words": len(m_ab.group(1).split()) if m_ab else 0,
        "body_words_excl_refs": len(body.split()),
        "total_words_incl_refs": len(text.split()),
        "n_main_figures": len(main_figs),
        "n_supp_figures": len(supp_figs),
        "n_bib_entries": len(bib_keys),
        "n_anchors_checked": len(anchors),
        "n_missing_anchors": len(missing_anchors),
        "highlights_lengths": [len(b) for b in hl_bullets],
        "errors": errors,
        "warnings": warnings,
        "status": "PASS" if not errors else "FAIL",
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
