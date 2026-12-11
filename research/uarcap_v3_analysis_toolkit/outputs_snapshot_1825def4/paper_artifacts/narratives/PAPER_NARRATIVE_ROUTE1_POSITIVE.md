# Paper Narrative Reserve — Route 1 (Conditional: Diagnostic + Method Paper)

> **Activation Condition (STRICT)**: Activate ONLY IF formal P2 `F5 (QFES)` demonstrates statistically confirmed improvement (Holm-Bonferroni $p < 0.05$ on untouched `test2690`) over Original, whole-caption budget control (`F1`), AND pooled syntax-preserving random span deletion (`F2A/F2B`).
> **Current Status (2026-12-11T18:04:16.168857+00:00)**: `NOT YET TRIGGERED` — Formal `F5` is still pending on Ubuntu A6000 server. Zero conclusions below are pre-claimed.

## Proposed Structure (Conditional)
1. **Introduction & Empirical Diagnosis**: Scaling external retrieval corpora from 6.5K (MSR-VTT) to 1.09M (VideoUFO FULL) degrades CIDEr under faithful text-only EVCap (`CONF_1` confirmed negative) and amplifies k=5→k=7 degradation (`CONF_2` confirmed negative), while D/CF reranking fails to rescue scaling (`CONF_3` confirmed).
2. **Corpus & Case Mechanism Analysis**: Complementarity (2,227 vs 2,364 unique reference-token wins), verbosity/length gap (+56% words, weak linear correlation), and three distinct evidence failure modes (local modifier pollution, core entity error, whole-sentence mismatch).
3. **Method (QFES)**: Syntax-constrained intra-sentence span pruning combining visual prompt-conditioned X-CLIP relevance and cross-caption consensus under exact full-prompt token budget control.
4. **Confirmatory & Generalization Experiments**: P2 F1–F5 ablation grid (`Table 2`), P3 cross-scale transfer, P6 decoupled fusion, P7 zero-tuning MSVD transfer, P8 redundancy mechanism probes, and P9 VidHalluc ACH-MCQ cross-task factuality check.
5. **Limitations & Epistemic Boundaries**: CIDEr, BLEU-1..4, METEOR, and ROUGE-L measure surface n-gram similarity to reference captions, NOT factual correctness or hallucination rate. Core-entity protection limits correction of whole-subject retrieval errors (e.g., `video9141`).
