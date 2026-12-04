# Pre-Submission Author Checklist & Journal Decision Guide — UARCap v3.0.1

## 1. Automated & Independent Verification Status (`v3.0.1` Frozen)
- [x] **0 P0 defects** across scientific validity, statistical source consistency, typography, and 4-format parity (`V3_0_1_FINAL_AUDIT_REPORT.json`).
- [x] **Abstract:** Compressed to **226 words** (within 200–250-word target; adjust if target journal caps at 150 or 200 words).
- [x] **Title:** Semantically complete (*"When Retrieved Text Helps, Hurts, or Buffers Conflict..."*).
- [x] **Statistical source purity:** 100% of pre-registered formal estimates and CIs (`G1`, `H1`, `H2`, `H3`, `H4`, `S1`) pulled strictly from frozen server JSONs (`4037461f`), including `H4` `[-0.168, +2.389]`; independent Windows recomputation Monte Carlo variance ($\le 0.26\text{ pp}$; exact `0.000 pp` Wald parity) logged separately.
- [x] **Protocol hierarchy fidelity:** `H1`/`H2` = pre-registered primary; `H3` = pre-specified auxiliary position analysis (Holm-5); `H4` = auxiliary cross-configuration contrast.
- [x] **63 / 63 verified BibTeX references cited cleanly** (`0` missing, `0` uncited).
- [x] **Remote SHA-256 verification:** `SHA256SUMS_V3_0_1_GITHUB.txt` contains strictly GitHub-tracked files (`100%` verifiable on any fresh clone), separated from `audit/SHA256SUMS_V3_0_1_LOCAL_BUILD.txt`.

---

## 2. Critical Author Decisions Required Before Journal Submission

### A. Target Journal Selection (Empirical / Diagnostic Venue Fit)
Because UARCap v3.0.1 is explicitly positioned as a **controlled empirical diagnostic & measurement study** (no new training algorithm), select venues that value rigorous empirical analysis and reproducibility:
- **Strong Q2 fits:** *Information Processing & Management (IPM)*, *ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM)*, *Computer Vision and Image Understanding (CVIU)*, *Knowledge-Based Systems (KBS)*, *Neurocomputing*, *Displays* (note Fang et al. 2026 published in *Displays*!).
- Confirm each target journal's exact limits before upload:
  1. Abstract word limit (some journals cap at 150–200 words vs. 250 words).
  2. Reference format (`unsrtnat` numeric vs. `elsarticle-num`, `ACM-Reference-Format`, or author-year `apa`).
  3. Whether Supplementary Material is uploaded as a separate PDF (`Supplementary_Materials_v3.0.1.pdf`) and whether editable LaTeX/Word source is required at first submission.

### B. Double-Blind Anonymization vs. Public GitHub Repository Risk
> **IMPORTANT WARNING:** Using *"Anonymous Authors"* in the manuscript header does **not** automatically preserve anonymity if the public GitHub repository (`https://github.com/Aksnes5/UARCap`) remains searchable under author handle `Aksnes5` or commit history!

- **Do NOT delete historical repositories or commits** (preserve full frozen audit trail!).
- **If submitting to a SINGLE-BLIND journal** (many Elsevier journals such as *Displays*, *KBS*, *Neurocomputing*, *IPM* use single-blind or optional double-blind — verify the exact journal policy!):
  1. Replace `Anonymous Authors` and `Affiliation withheld...` with full author list, affiliations, ORCIDs, and corresponding author email.
  2. Insert the permanent archival repository URL and exact frozen commit SHAs in the *Data and code availability* section.
- **If submitting to a DOUBLE-BLIND journal** (e.g., *ACM TOMM*, *CVIU*, or double-blind tracks):
  1. Check the journal's policy on public code/preprints during review.
  2. Package the reproducibility bundle (`final_v3_0_1_final_submission/` + frozen manifests/scripts) as an **anonymous review archive** (e.g., Anonymous GitHub / OSF view-only anonymous link, or direct journal supplementary zip upload) stripped of author Git handles (`Aksnes5`) and local Windows paths (`C:\Users\28386`, `D:\Antigravity`).
  3. Consider temporarily making the working GitHub repository private during double-blind review if allowed by journal policy (without deleting any commits or branches).

### C. Final Local Word / Author Metadata Checks
- [ ] Add funding / acknowledgments / CRediT author contribution statement (required by Elsevier journals) once de-anonymized.
- [ ] If uploading `UARCap_Manuscript_v3.0.1.docx`, open once in Microsoft Word to confirm Cambria Math rendering of the 756 inline + 7 display native OMML equations and check final Word pagination.
- [ ] Keep frozen `v2.3.1 B+` (`8d171845`) completely untouched until final acceptance.
