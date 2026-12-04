"""Automated report generator and SHA-256 evidence packager for Direction D results."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, atomic_write_text, read_json, resolve_git_sha, sha256_file, utcnow


def generate_summary_markdown(
    track_a_analysis: dict[str, Any],
    track_b_analysis: dict[str, Any],
    validation_receipt: dict[str, Any],
) -> str:
    banner = track_a_analysis.get("data_authenticity_banner", "UNKNOWN")
    lines = [
        f"# UARCap Direction D — Automated Analysis Summary ({banner})",
        "",
        f"- **Generated UTC:** `{utcnow()}`",
        f"- **Git SHA:** `{resolve_git_sha()}`",
        f"- **Validation Passed:** `{validation_receipt.get('overall_passed')}`",
        "",
        "## Track A — Captioning (MSR-VTT test2690, visual_topn=1)",
        "",
        "| Contrast | Estimate (CIDEr) | SE | 95% Block-t CI | Holm-3 p |",
        "|---|---:|---:|---|---:|",
    ]
    for cname, c in track_a_analysis["primary_contrasts_holm3"].items():
        lines.append(
            f"| `{cname}` | {c['estimate']:+.3f} | {c['se_primary']:.3f} | "
            f"[{c['ci95_block_t'][0]:+.3f}, {c['ci95_block_t'][1]:+.3f}] | {c['holm_p']:.4g} |"
        )
    lines.extend([
        "",
        f"- Additive identity `C1 + C2 + C3 == A7_REAL - A1` max residual: `{track_a_analysis['additive_identity_check']['max_per_video_abs_residual']:.2e}`",
        "",
        "## Track B — Video Action-Conflict QA (VidHalluc ACH shared600, 3 Models)",
        "",
        "| Model | J1 (REAL−COH) | J2 (COH−DISP) | J3 (DISP−S1) | H2_EREAL | ΔNEU (REAL−COH) | ΔNEG (REAL−COH) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for m, pm in track_b_analysis["per_model"].items():
        j1 = pm["J1_REAL_minus_COH"]["net_buffering_diff"]["estimate"]
        j2 = pm["J2_COH_minus_DISP"]["net_buffering_diff"]["estimate"]
        j3 = pm["J3_DISP_minus_SINGLE"]["net_buffering_diff"]["estimate"]
        h2 = pm["H2_EREAL_reference"]["net_buffering_diff"]["estimate"]
        dn = pm["J1_REAL_minus_COH"]["neu_accuracy_diff"]["estimate"]
        dg = pm["J1_REAL_minus_COH"]["neg_accuracy_diff"]["estimate"]
        lines.append(f"| `{m}` | {j1:+.3f} pp | {j2:+.3f} pp | {j3:+.3f} pp | {h2:+.3f} pp | {dn:+.3f} pp | {dg:+.3f} pp |")
    lines.append("")
    return "\n".join(lines)


def package_delivery_directory(delivery_root: Path) -> dict[str, Any]:
    """Generate SHA-256 ledger over all non-mock files in a delivery directory."""
    delivery_root = Path(delivery_root)
    files = sorted(
        p for p in delivery_root.rglob("*")
        if p.is_file() and p.name != "DELIVERY_SHA256SUMS.txt"
    )
    entries = []
    for f in files:
        rel = f.relative_to(delivery_root).as_posix()
        entries.append(f"{sha256_file(f)}  {rel}")
    atomic_write_text(delivery_root / "DELIVERY_SHA256SUMS.txt", "\n".join(entries) + "\n")
    manifest = {
        "schema": "uarcap_direction_d.delivery_manifest.v1",
        "generated_utc": utcnow(),
        "git_sha": resolve_git_sha(),
        "n_files": len(entries),
        "sha256sums_file": "DELIVERY_SHA256SUMS.txt",
    }
    atomic_write_json(delivery_root / "DELIVERY_MANIFEST.json", manifest)
    return manifest
