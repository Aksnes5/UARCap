# Final Literature & Novelty Verification (G1-2x2 & E-Real)

Executed prior to freezing Package 2 (`2026-12-03`) to verify exact positioning against 2024–2026 published and preprint literature and ensure no direct duplication.

---

## 1. Real Multi-Evidence Conflict Buffering/Amplification & Position Effects (`E-Real`)

| Closest Literature Stream | Representative Works (2024–2026) | What Existing Work Established | Specific Incremental Contribution of `E-Real` |
|---|---|---|---|
| **Single-statement multimodal conflict benchmarks** | *Words or Vision* (Deng et al., CVPR 2025), *CMC-Bench* (Catapang, MAGMaR 2026), *Do Images Speak Louder than Words?* (Zhang et al., EACL 2026), *VisualTrust* (Zhu et al., arXiv:2610.21159) | Documented severe accuracy drops under **isolated single-sentence/single-claim conflicts** and showed high baseline accuracy does not guarantee claim resistance. | Directly tests whether single-sentence conflict is **diluted, preserved, or amplified** when embedded inside **6 real retrieved VideoUFO captions** from a 1.09M-clip external index, across 5 frozen video systems (legacy + modern) with wrapper-matched single-sentence baselines. |
| **Multi-document positional bias (primacy/recency) in text & multimodal RAG** | *Lost in the Middle* (Liu et al., TACL 2024); 2025–2026 multimodal RAG primacy/position studies (e.g., *Lost at the End: Primacy Bias in Multimodal RAG*; *Who is in the Spotlight*) | Showed LLM/MLLM accuracy depends on where a relevant or distracting chunk appears in a multi-document context (U-shaped, primacy, or recency bias depending on architecture). | Quantifies controlled conflict **insertion-slot sensitivity (`TOP1` vs `TOP7`)** specifically for **video action QA with real external VideoUFO captions**, paired with matched `NEU` controls at identical slots across 5 video-language configurations (without conflating insertion slot with retrieval rank). |
| **Multi-evidence video RAG & conflict perturbation** | *Graph-to-Frame RAG* (Yang et al., CVPR 2026), *HERBench* (Ben-Ami et al., CVPR 2026), *Astute RAG* (Wang et al., ACL 2025), *When RAG Hurts* (Zhao et al., ICML 2026) | *Graph-to-Frame RAG* compared real graph retrieval with 10/20/40% graph perturbations on video QA; *Astute RAG* studied multi-passage conflict resolution in text QA. | No prior study pairs **unmodified 1.09M VideoUFO cross-video retrieved captions (`R6_real`)** with **matched controlled `NEG`/`NEU` insertion at `TOP1`/`TOP7` + wrapper-matched `S1` baselines** across 5 frozen video models (including Qwen3.5-9B/27B, Qwen3.8-27B, Mistral-24B, Video-LLaMA-7B) on the exact same 600 official VidHalluc ACH items already profiled for natural `R1/R3/R7` paired transitions. |

**Novelty Guardrail:** We do **NOT** claim novelty merely from "prior work used single-sentence evidence." The concrete increment is **empirical quantification of conflict persistence/dilution and slot sensitivity inside authentic million-clip external video caption packs across 5 frozen systems**, directly bridging Track B's natural retrieval (`R7`) and single-sentence conflict (`NEG`) regimes.

---

## 2. Retrieved Text vs. Retrieved Visual Feature Decoupling (`G1-2x2`)

| Closest Literature Stream | Representative Works (2024–2026) | What Existing Work Established | Specific Incremental Contribution of `G1-2x2` |
|---|---|---|---|
| **Retrieval-augmented captioning & multimodal prompt decoupling** | *SmallCap* (Ramos et al., CVPR 2023), *EVCap* (Li et al., CVPR 2024), *Displays* (Fang et al., 2026), *Understanding Retrieval Robustness* (Li et al., ACL 2024), *ViPCap / DualCap* (2024–2025) | Showed retrieved text prompts aid rare concepts while query visual grounding prevents blind-LM hallucination; *Li et al.* (ACL 2024) perturbed retrieved caption relevance/ordering in image captioning. | Existing ablations typically toggle *query* image vs. text or swap retrieval modules during training. `G1-2x2` performs an exact **frozen-checkpoint 2×2 factorial over retrieved text budget ($k\in\{1,7\}$) × retrieved visual-feature budget ($v\in\{1,7\}$)** on held-out MSR-VTT `test2690` ($n=2{,}690$, 2,004 YouTube clusters) under an identical 1.09M VideoUFO index, testing whether the previously documented `A1 − A7 = +2.93` CIDEr degradation arises from retrieved text expansion, retrieved visual expansion, or their interaction—paired with strict caption-string vs. CIDEr change accounting. |

**Duplication Verdict:** Zero direct duplication detected; both `E-Real` and `G1-2x2` fill concrete, sharply bounded empirical gaps in the 2024–2026 literature and directly strengthen UARCap's core narrative without requiring human annotation or speculative new architectures.
