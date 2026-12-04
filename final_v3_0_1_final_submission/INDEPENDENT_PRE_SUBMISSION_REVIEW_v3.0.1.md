# Independent Pre-Submission Manuscript Review Report — UARCap v3.0 $\to$ v3.0.1

**Reviewed Frozen Candidate:** `8ca3c403f39e223679fe0415db786986ed3f7cb7` (`antigravity/uarcap-v3.0-package2-integrated`)  
**Final Frozen Revision:** `UARCap v3.0.1 Final Submission Candidate` (`antigravity/uarcap-v3.0.1-final-submission`)  
**Reviewer Stance:** Independent pre-submission SCI Q2/Q3 peer review reading the compiled PDFs, LaTeX sources, editable Word DOCX, Markdown, all 6 vector figures, all 63 references, and raw statistical provenance JSONs.

---

## 1. Explicit Fixes Implemented in `v3.0.1`

1. **Eliminated Over-Exclusive Causal Attribution in `G1` (Fig. 2, §1, §7.1, §8):**
   - Replaced *"external text expansion drives the entire loss"* (Fig. 2 caption) and *"localized strictly to external text expansion"* (§7.1, §8) with precise factorial wording: **external text budget expansion is the primary negative driver within this factorial design ($\Delta_{\text{text}} = -2.944$, Holm-5 $p = 4.45\times 10^{-7}$), while the mean visual effect lies within the pre-registered $\pm 0.75$ practical equivalence range ($\Delta_{\text{vis}} = +0.009$, Holm-5 $p = 0.950$)**.
   - Full-manuscript semantic scan verified **0 remaining occurrences** of `"entire loss"` or `"strictly to external text"`.
2. **Restored Exact Protocol Hierarchy for `H1` / `H2` / `H3` / `H4` (`PKG2_FROZEN_PROTOCOL.json`):**
   - Corrected Table 1, §3.3, Table 4 caption/notes, Supplementary Fig. S2a, and Supplementary Table S4 to state explicitly: **`H1` and `H2` are the pre-registered primary families**, **`H3` is the pre-specified auxiliary insertion-slot analysis** (carrying its own five-model Holm-5 adjustment), and **`H4` is an auxiliary cross-configuration contrast**. No hypothesis was redefined or re-tested.
3. **Resolved `H4` Bootstrap CI Source Mismatch (`[-0.168, +2.425]` $\to$ `[-0.168, +2.389]`):**
   - Source-level audit across all 21 E-Real contrasts confirmed **exact `0.000 pp` parity** between frozen server JSON (`4037461f`) and Windows independent recomputation on every analytical CGM Wald CI (`[-0.148, +2.315]` for `H4`), and tiny expected Monte Carlo RNG resampling variance ($\le 0.26\text{ pp}$ across $B=2,000$ draws) on independent bootstrap streams.
   - Unified **100% of pre-registered formal estimates and CIs** (`G1`, `H1`, `H2`, `H3`, `H4`, `S1`) strictly to the frozen server formal JSONs (`4037461f`) — changing `H4` CI from `[-0.168, +2.425]` to **`[-0.168, +2.389]`** in §5.2, Table 4 notes, and the Claim-to-Evidence Matrix — while documenting the independent recomputation Monte Carlo envelope separately in §3.4, Supplementary Table S1, and `QUANTITATIVE_DATA_AUDIT_REPORT_v3.0.1.md`.
4. **Separated Remote GitHub SHA-256 Manifest from Local Build Logs:**
   - Removed the 3 `.gitignore`-excluded LaTeX `.log` files (`*.log`) from the remote delivery checksum manifest.
   - Created **`SHA256SUMS_V3_0_1_GITHUB.txt`** generated strictly from `git ls-files` so **100% of entries exist on GitHub and pass remote verification** (`sha256sum -c`), separated cleanly from `audit/SHA256SUMS_V3_0_1_LOCAL_BUILD.txt`.
5. **Tightened Abstract & Clarified Transitive Title Semantics:**
   - **Title:** Refined *"When Retrieved Text Helps, Hurts, or Attenuates..."* $\to$ ***"When Retrieved Text Helps, Hurts, or Buffers Conflict: A Controlled Diagnostic Study of External Evidence in Frozen Video--Language Pipelines"*** (fixes missing grammatical object without changing topic or inflating claims).
   - **Abstract:** Compressed from `312` words to **`226` words** (strictly within the 200–250-word range), removing secondary decimals, full model version strings, exploratory `n=510` details, and non-core $p$-values while sharpening the 5 core scientific takeaways and scope boundaries.
6. **Closed Two Minor Reference & Typography Polish Items Discovered During Independent Review:**
   - Added missing in-text benchmark citations `\cite{xu2016msrvtt}` (MSR-VTT) and `\cite{chen2011msvd}` (MSVD) in §3.2 / §4.1 so **63 / 63** entries in `REFERENCES_VERIFIED_v3.0.1.bib` are cited cleanly (`0` missing, `0` uncited).
   - Eliminated the remaining `3.9 pt` monospace token overfull notice in Supplementary Section S2 (`0` LaTeX warnings across BOTH Main PDF and Supplement PDF!).

---

## 2. Paragraph-by-Paragraph Independent Scientific Review (Section 3)

| Review Criterion | Independent Reviewer Verdict | Evidence from Full-Text Semantic Inspection |
|---|---|---|
| **1. Residual "patchwork / stitched-together" feel** | **RESOLVED (Low Risk)** | Option C pruning cleanly removed `B3/B7HQ/B7LQ`, `T3V7/T7V3`, MSVD/CaReBench clutter, and secondary control grids to Supplementary. The 12-page main manuscript moves cleanly through a single 5-stage funnel (*Access $\to$ Channel Decoupling $\to$ Natural vs. Conflict $\to$ Realistic Multi-Caption Regulation $\to$ Paired Turnover*). |
| **2. Clarity of Introduction & single core RQ** | **PASS** | §1 opens directly from the retrieval-access vs. utility gap, states one overarching RQ, maps the 5-stage funnel in Fig. 1, declares the two methodological guardrails upfront, and lists exactly 3 substantive empirical/diagnostic contributions. |
| **3. Experimental motivation for G1 $\to$ Track B transition** | **PASS** | §4.2 establishes external text expansion as the primary negative driver in EVCap, and §5 explicitly introduces Track B as an *experimentally motivated progression* over the shared 1.09M VideoUFO index and Video-LLaMA anchor without claiming cross-task causal identity. |
| **4. Natural integration of E-Real** | **PASS** | §5.2 follows directly after §5.1 on the exact same 600 VidHalluc ACH items and 5 frozen systems, seamlessly resolving the isolated-sentence vs. multi-caption gap rather than reading like a tacked-on appendix. |
| **5. Redundancy / statistical wall-of-text check** | **PASS (Improved in v3.0.1)** | Compressing the Abstract (`312 → 226` words) eliminated the main readability bottleneck. Main text has zero repeated tables/figures; prose highlights directional takeaways while Tables 2–4 carry full statistical precision. |
| **6. Architectural explanation vs. verified causal mechanism** | **PASS** | §4.2 and §7.1 explicitly classify `fusion_train()` softmax-centroid pooling + GRU gating as *verifiable implementation facts* offering a *plausible explanation*, explicitly noting that no gating ablation was run. |
| **7. CIDEr vs. semantic factuality boundary** | **PASS** | Abstract, §1, §4.2, §6, Fig. 4 caption, and §7.2 consistently enforce that PTB CIDEr measures lexical n-gram reference agreement, never factual hallucination. |
| **8. `n=510` `NEITHER` subset framing** | **PASS** | Strictly labeled *exploratory lexical stratification*; exact case-insensitive substring rule and blind spots (paraphrases, synonyms, scene cues) are documented in §5.2 and Supplementary S4; never claimed as proven non-semantic or length mechanism. |
| **9. 27B absolute-equivalence & ceiling interpretation** | **PASS** | Exact baselines (`Qwen3.5-27B`: `96.33%` / `95.83%`; `Qwen3.8-27B`: `97.17%` / `97.00%` / `96.67%`) reported individually; §5.2 and §7.2 explicitly explain why `±3.0 pp` is 2.6–4.5$\times$ wider than `|\Delta_{S_1}|` and does *not* establish proportional equivalence. |
| **10. Clear separation of pre-registered, auxiliary, exploratory & retrospective analyses** | **PASS (Hardened in v3.0.1)** | Table 1, §3.3, Table 4, §5.2, §6, and Supplementary S1–S5 cleanly distinguish: Pre-registered Primary (`G1` Holm-5; `E-Real H1/H2` Holm-5), Pre-specified Auxiliary (`H3` Holm-5), Auxiliary (`H4`; Video-LLaMA `n=600`/`n=527` error shifts & exact transitions), Exploratory (`n=510` no-mention), and Retrospective (`val497` turnover; Track B `R1→R7`; `S1−P0`). |

---

## 3. Figures, Tables, Cross-References & 63-Reference Audit (Section 4)

- **Main Figures (4 figures):** Every figure carries a unique, indispensable scientific role — Fig. 1 (unified progression + explicit non-causal Track A $\to$ B dashed boundary), Fig. 2 (G1 arms + Holm-5 CI forest + rewrite bars), Fig. 3 (E-Real $S_1$ vs $H_1$ CIs + $H_2$ classification + exploratory/wrapper checks), Fig. 4 (strictly separated Track A CIDEr turnover, Track B QA flips, and auxiliary Video-LLaMA `n=600`/`n=527` error shifts). Visual page-by-page inspection confirms legible $\ge 7\text{ pt}$ typography, crisp vector rendering, and zero label/legend collisions.
- **Main Tables (4 tables):** Flush with double-column `\textwidth` margins, readable at 100% print scale (`6.65–7.5 pt` native LaTeX typography without `\resizebox` shrinking), exact CI/symbol consistency across text, tables, and figures.
- **Main $\leftrightarrow$ Supplement Cross-References:** 100% exact 1-to-1 verified (`Sections S1–S5`, `Figs. S1–S2`, `Tables S1–S7` all exist and match every main-text citation).
- **63-Reference Audit:** All 63 entries in `REFERENCES_VERIFIED_v3.0.1.bib` are real, accessible, metadata-verified, and cited accurately in context (`0` missing, `0` uncited, `0` fabricated DOIs/arXiv IDs).

---

## 4. Final P0 / P1 / P2 Register (`v3.0.1` Frozen State)

- **P0 (Blocking Scientific / Statistical / Provenance / Layout Defects):** **0 items.**
- **P1 (Venue Strategy & Scope Realities — No Further Edits Needed):**
  1. Pure empirical/diagnostic study (no new model/algorithm): target SCI Q2/Q3 journals welcoming rigorous empirical/evaluation studies (*IPM*, *ACM TOMM*, *CVIU*, *KBS*, *Neurocomputing*, *Displays*) rather than algorithm-only venues.
  2. Single inherited captioner + PTB CIDEr in Track A, 27B high-baseline ceiling on `H2`, no new human factuality grading, and Linux-verified (not Windows-Java-rerun) G1 PTB CIDEr — all transparently bounded in §3.4 & §7.2.
- **P2 (Author Pre-Upload Actions):**
  1. **Double-blind anonymization & public GitHub risk (CRITICAL):** Replacing author names with *"Anonymous Authors"* in the PDF does **not** prevent reviewers from finding the public GitHub repository (`github.com/Aksnes5/UARCap`) if they search unique project identifiers (`UARCap`, `VideoUFO` + `VidHalluc` + exact numbers). See `PRE_SUBMISSION_AUTHOR_CHECKLIST_v3.0.1.md` for exact venue-dependent anonymization actions (do **not** delete historical repos; use an anonymous review mirror/OSF zip or check whether the target journal is single-blind vs. double-blind).
  2. Final journal style adjustments (bibliographic style, word/page caps, single- vs. double-blind author block, Word local Cambria Math check if uploading `.docx`).
