# Structural & Content Change Report: `v2.3.1 B+` $\to$ `v3.0` $\to$ `v3.0.1 Final Submission Candidate`

> Tracks both (A) the structural refactoring from frozen `v2.3.1 B+` (`8d171845`) to `v3.0` (`8ca3c403`), and (B) the final pre-submission surgical revisions from `v3.0` to frozen **`v3.0.1`**.

## Part A. Major Structural Evolution (`v2.3.1 B+` $\to$ `v3.0`)
- Unified around a single overarching RQ and 5-stage diagnostic funnel (*Access $\to$ Channel Decoupling $\to$ Natural vs. Conflict $\to$ Realistic Multi-Caption Regulation $\to$ Paired Turnover*).
- Promoted pre-registered `G1` $2\times 2$ factorial (`n=2,690`, 2,004 clusters; Fig. 2, Table 2) and pre-registered 18,000-inference `E-Real` (`n=600`, 5 frozen VLMs; Fig. 3, Table 4) to main pillars, paired with unified item-level turnover & auxiliary error-category analysis (Fig. 4).
- Pruned superseded `B3/B7HQ/B7LQ` ($p=0.057/0.061$), early `val497` `T3V7/T7V3`, MSVD/CaReBench/Adaptive-$k$/Oracle tables, full `2,783` tables, `n=300` control plots, and `H3` slot forest plot into the 5-page Supplement (`Sections S1–S5`, `Figs. S1–S2`, `Tables S1–S7`); permanently excluded `Route F` (`6004b884`).

## Part B. Final Targeted Pre-Submission Revisions (`v3.0` `8ca3c403` $\to$ `v3.0.1`)
1. **Eliminated over-exclusive G1 wording:** Changed Fig. 2 *"drives the entire loss"* and §7.1/§8 *"localized strictly to external text expansion"* to *"primary negative driver within this factorial design"* paired with visual mean inside $\pm 0.75$ practical equivalence.
2. **Enforced exact `PKG2_FROZEN_PROTOCOL.json` hierarchy:** Separated `H1`/`H2` (**pre-registered primary**), `H3` (**pre-specified auxiliary position analysis**, Holm-5), and `H4` (**auxiliary cross-configuration contrast**) across Table 1, §3.3, Table 4, and Supplementary Fig. S2a/Table S4.
3. **Eliminated statistical source mixing on `H4` CI:** Replaced independent-RNG `[-0.168, +2.425]` with authoritative frozen server formal JSON value **`[-0.168, +2.389]`** across §5.2, Table 4 notes, and Claim-to-Evidence Matrix; documented independent recomputation Monte Carlo envelope ($\le 0.257\text{ pp}$, `0.000 pp` Wald diff) separately.
4. **Tightened Abstract & clarified Title:** Refined title to *"When Retrieved Text Helps, Hurts, or Buffers Conflict: A Controlled Diagnostic Study of External Evidence in Frozen Video--Language Pipelines"*; compressed Abstract from `312` to **`231` words**.
5. **Completed 63/63 BibTeX coverage & 0-warning Supplement:** Added `\cite{xu2016msrvtt}` and `\cite{chen2011msvd}` (`63/63` cited, `0` uncited) and fixed the `3.9 pt` monospace break in Supplement S2 (`0` LaTeX warnings across both PDFs).
6. **Separated GitHub vs. Local SHA-256 checksums:** Created `SHA256SUMS_V3_0_1_GITHUB.txt` strictly over Git-tracked files (excluding `.gitignore`-ignored `*.log` files) alongside `audit/SHA256SUMS_V3_0_1_LOCAL_BUILD.txt`.
