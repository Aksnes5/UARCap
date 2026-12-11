# Paper Narrative Reserve — Route 2 (Conditional: Rigorous Diagnostic & Negative-Result Study)

> **Activation Condition (STRICT)**: Activate IF formal P2 `F5 (QFES)` fails to beat Original, fails to beat whole-caption budget control (`F1`), or is indistinguishable from syntax-preserving random span deletion (`F2A/F2B`) under Holm-Bonferroni correction.
> **Current Status (2026-12-11T18:04:16.168857+00:00)**: `STANDBY RESERVE` — Already supported by confirmed P0/P1/P5 negative findings (`CONF_1`, `CONF_2`, `CONF_3` all Holm-confirmed; P5 adaptive policies show no Holm-significant gain over fixed-k).

## Proposed Structure (Conditional)
1. **Core Research Question**: Does scaling an external video-caption retrieval database 167× (6.5K → 1.09M) improve retrieval-augmented video captioning, and can post-retrieval reranking, adaptive budgeting, or intra-sentence evidence pruning recover the gap?
2. **Confirmed Negative Scaling Findings (`P0`, `P1`, `P4A`)**: Strict nested-corpus evidence across 6 scales and independent sampling chains proving larger out-of-domain corpora consistently lower lexical captioning metrics, worsened at higher `k` and not solved by D/CF reranking.
3. **Why Naive Hypotheses Fail (`P2` Controls, `P5`, `P8`)**:
   - Disentangling total prompt token budget (`F1`), generic syntax-constrained modifier pruning (`F2A/F2B`), and query-guided span scoring (`F3/F4/F5`).
   - Demonstrating that simple length correlation is weak and that metric drops (e.g., `video9174` volleyball) conflate phrasing style with genuine factual errors (`video9141` robotic arm).
4. **Scientific Contributions Even Under Null QFES Result**:
   - Reproducible nested-corpus diagnostic benchmark + decoupled fusion verification (`SP08`).
   - Clear taxonomy separating local modifier noise vs core-entity conflict vs metric-sensitivity artifacts, motivating future entity-level rejection (G1) and calibrated multi-corpus retrieval (G3).
5. **Epistemic Discipline**: CIDEr, BLEU-1..4, METEOR, and ROUGE-L measure surface n-gram similarity to reference captions, NOT factual correctness or hallucination rate.
