# UARCap v3.1.0 final status

The diagnostic manuscript is ready for archival and review. It integrates the formal Direction D, two-model E1 and completed E2 results through the morning of 2026-12-05 (Asia/Shanghai). The strict original-method replication and corpus-only substitution are ongoing separately and have no results in this release.

The release branch is `codex/uarcap-v3.1.0-direction-d-integrated`, based on `f520d4e5f7ed30d5d07d1f6028bf51e442509cf5`. The sole added repository directory is `final_v3_1_0_direction_d_integrated/`. The v3.0.2 publication tree is preserved.

| Deliverable | Path |
| --- | --- |
| Publication manuscript, 15 pages | [UARCap_Manuscript_v3.1.0_Publication.pdf](UARCap_Manuscript_v3.1.0_Publication.pdf) |
| Supplement, 10 pages | [Supplementary_Materials_v3.1.0.pdf](Supplementary_Materials_v3.1.0.pdf) |
| Editable manuscript, supplement and references | [latex/](latex/) |
| Publication figures and figure inputs | [figures/](figures/) |
| Pinned analyses, receipts and source excerpts | [evidence_inputs/](evidence_inputs/) |
| Versioned master and machine-readable audit | [audit/](audit/) |
| Quantitative audit | [V3_1_0_QUANTITATIVE_AUDIT_REPORT.md](V3_1_0_QUANTITATIVE_AUDIT_REPORT.md) |
| Changes from the pinned manuscript | [V3_1_0_CHANGELOG.md](V3_1_0_CHANGELOG.md) |

## Rebuild

From this directory, use Python with NumPy, Matplotlib and pypdf, and a TeX Live installation with pdfLaTeX, BibTeX and the supplied preamble packages. The build script regenerates the master, new tables, updated overview and five new figures, then compiles both PDFs. Use `--tex-bin` when TeX is outside `PATH`.

```sh
python scripts/build_paper.py --log-dir build-logs
python scripts/audit_v3_1_0_manuscript.py --logs build-logs
```

The other six figures ship as the original vector PDFs, SVGs and PNGs. To reproduce them in a separate copy of this directory, run `python scripts/generate_v3_0_figures.py --root .` in that copy. The inherited script also rebuilds its original overview. Run the v3.1.0 build to restore the new overview.

The audit can verify both full upstream ledgers when `--full-direction-d` and `--full-extension` point to the respective pinned delivery directories. The packaged evidence and digests support local verification of each input used in the paper.
