# Conditional Research Decision Tree (Post-Formal P2 F5)

```mermaid
flowchart TD
    S0["Wait for Formal P2 F1-F5 Completion on test2690 (Zero Protocol Edits)"] --> Q1{"Does F5 beat Original (Holm p < 0.05)?"}
    Q1 -- "No (Case E)" --> R2["Route 2: Diagnostic + Negative Result Paper; run F-C / F-A probes; consider G1 pilot on dev300"]
    Q1 -- "Yes" --> Q2{"Does a single signal (F3 or F4) beat F5 by >0.15?"}
    Q2 -- "Yes (Case D)" --> RD["Report F1-F5 transparently (NO post-hoc swap); audit alpha calibration on external dataset"]
    Q2 -- "No" --> Q3{"Does F5 beat F1 Whole-Caption Budget (Holm p < 0.05)?"}
    Q3 -- "No (Case B)" --> RB["Budget-compression dominates; emphasize F1 + OPT_FA length probe + P5-A3"]
    Q3 -- "Yes" --> Q4{"Does F5 beat Pooled Random Span F2A/F2B (Holm p < 0.05)?"}
    Q4 -- "No (Case C)" --> RC["Syntax-preserving modifier pruning drives gain; run OPT_FC + consider G1 entity-risk pilot"]
    Q4 -- "Yes (Case A)" --> R1["Route 1: Diagnostic + Method Paper; prioritize P3 cross-scale, P6 fusion, P7 MSVD, P9 VidHalluc"]
```

> **Hard Discipline**: None of Cases A–E alters the frozen confirmatory family (`CONF_1..CONF_8`) or Holm-Bonferroni correction. Candidate methods G1–G3 remain `NOT_AUTHORIZED_FOR_PRODUCTION` and require independent external validation (e.g. P7 MSVD `test670`) if triggered.
