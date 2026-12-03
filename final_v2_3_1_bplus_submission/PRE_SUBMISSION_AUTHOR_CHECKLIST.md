# UARCap v2.3.1 B+ — Pre-Submission Author Completion Checklist

This candidate release (`UARCap v2.3.1 B+`) is intentionally formatted as an **anonymous peer-review candidate** (`Anonymous Authors`, withheld affiliation/email, withheld personal repository URL, clean journal-ready running headers with zero internal version tags).

Before submitting to a **non-blind (single-blind)** journal or preparing a **camera-ready** version, please complete the following author-specific metadata fields and re-run `latex/build_v2_3_1_bplus.ps1 -SkipFigures -RunAudit` to regenerate synchronized PDF, Word DOCX, Markdown, and SHA-256 outputs automatically:

---

## 1. Author Identity & Correspondence (`latex/UARCap_Manuscript_v2.3.1_BPLUS.tex` & `Supplementary_Materials_v2.3.1_BPLUS.tex`)

- [ ] **Author Full Names & Author Order**: Replace `Anonymous Authors` (L135 of Main TeX; L107 of Supplement TeX) and update `pdfauthor={...}` (L58 of Main TeX).
- [ ] **ORCID iDs**: Add ORCID identifiers if required by target journal (e.g., Elsevier / Springer / IEEE).
- [ ] **Institutional Affiliations**: Replace `Affiliation withheld for anonymous peer review` with full department, university/institution, city, postal code, and country.
- [ ] **Corresponding Author Designation & E-mail**: Replace the Page-1 anonymous review footnote (L175 of Main TeX) with the corresponding author's official institutional e-mail address.
- [ ] **Companion Exporter Sync (`scripts/export_v2_3_1_bplus_companions.py`)**: Update the `author`, `affiliation`, and `correspondence` dictionary fields (L785–787) to match the camera-ready LaTeX frontmatter before regenerating DOCX/MD.

## 2. Mandatory Journal Governance Statements

- [ ] **CRediT Author Contribution Statement**: Add per-author CRediT roles (Conceptualization, Methodology, Software, Validation, Formal analysis, Data Curation, Writing – Original Draft, Writing – Review & Editing, Supervision, Funding acquisition).
- [ ] **Funding Statement**: Confirm whether this work received external grants/funding (or insert *"This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."*).
- [ ] **Declaration of Competing Interest**: Confirm the existing standard no-conflict declaration matches all co-authors' disclosures.
- [ ] **Ethics / Human Subjects Statement**: Confirm no IRB/ethics approval is required (all datasets are public third-party video benchmarks with zero new human subjects or manual annotation).
- [ ] **Generative AI / Editorial Assistance Disclosure** (if required by publisher policy): Add publisher-required disclosure wording per Elsevier/Springer/IEEE author guidelines.

## 3. Repository URL & Release Pointer (Non-Blind / Camera-Ready Only)

- [ ] **Restore Public Repository Link**: In `Data and code availability` (Main TeX L498), replace the double-blind placeholder `(repository URL withheld for anonymous peer review...)` with the archival public URL `https://github.com/Aksnes5/UARCap` and pinned release commit/tag.
- [ ] **Target Journal Template Check**: Verify whether the target journal requires a publisher-specific LaTeX class (e.g., `elsarticle.cls` for *Displays* / *Neurocomputing* / *KBS*, `sn-jnl.cls` for Springer, or `IEEEtran.cls`) or accepts the current two-column submission PDF + Word companion.
- [ ] **Highlights & Graphical Abstract** (if submitting to an Elsevier journal): Prepare 3–5 bullet Highlights (≤ 85 characters each) directly from the v2.3.1 B+ empirical findings; Fig. 1 or Fig. 3 can serve directly as a Graphical Abstract if requested.
