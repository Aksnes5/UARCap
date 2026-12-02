# Cover Letter Draft

**[Date: December 2026]**

**To:** Editor-in-Chief  
**[Target Journal Name — e.g., Information Processing & Management / Expert Systems with Applications / ACM Transactions on Multimedia Computing, Communications, and Applications]**

**Subject:** Submission of Original Research Article — *From Retrieval Access to Evidence Utility: A Multi-Model Diagnostic Study of External Memory, Conflict Vulnerability, and Training-Free Mitigation in Video-Language Models*

Dear Editor-in-Chief,

We are pleased to submit our original empirical and diagnostic research manuscript, *"From Retrieval Access to Evidence Utility: A Multi-Model Diagnostic Study of External Memory, Conflict Vulnerability, and Training-Free Mitigation in Video-Language Models,"* for consideration for publication in **[Target Journal Name]**.

Retrieval-augmented generation has rapidly expanded into video captioning and video understanding, yet practitioners still lack a rigorous empirical understanding of why scaling external video-caption corpora or increasing retrieval budgets frequently fails to improve—and can actively harm—frozen video-language models. Rather than introducing an incremental neural fusion module, our manuscript presents a unified, four-layer diagnostic study spanning open-ended video captioning (`MSR-VTT`, `MSVD`, `CaReBench`) and leakage-free official action ground truth (`VidHalluc ACH`) across five frozen architectures (`Video-LLaMA/EVCap-7B`, `Qwen3.5-9B`, `Qwen3.5-27B-FP8`, `Qwen3.8-27B-FP8`, and `Mistral-Small-3.2-24B-FP8`) coupled with a nested million-clip external datastore (`VideoUFO`, `10K` to `1,091,712` clips).

Our work offers four substantive contributions aligned with the readership of **[Target Journal Name]**:
1. **Million-clip access–utility divergence and granularity calibration:** Demonstrating that `99.4%–99.6%` Top-1 candidate turnover across two orders of magnitude of corpus expansion yields near-zero caption correlation, quantifying matched zero-evidence net utility (`+1.40` vs. `−1.54` PTB CIDEr points), and isolating the mathematical length-penalty collapse of `BLEU`/`CIDEr-D` under 232-word `CaReBench R-Full` references.
2. **Parallel five-model deconstruction of real retrieval vs. controlled conflict:** Independently verified across all `62,341` raw formal and no-video predictions on leakage-free official action ground truth, showing that models with nearly identical zero-evidence accuracy (`Qwen3.5-9B` vs. `27B`, `94.18%` vs. `94.75%`) differ sharply under conflict (`+5.61 pp` CGM interaction, Holm `p = 9.11×10⁻²⁴`), while bridging the exact `1.09M` `VideoUFO` index directly onto `VidHalluc` reveals a sharp dissociation between controlled conflict harm and natural retrieval gain (`Video-LLaMA` `+9.59 pp` weighted vs. small, non-significant shifts on modern models).
3. **Behavioral robustness controls across interface, position, and multi-evidence competition:** Combining same-model generative-letter vs. option-continuation evaluation (`Qwen3.5-9B`), four-way cyclic option permutation (`Video-LLaMA`), multi-evidence polarity competition across four modern models, and four-model no-video diagnostics under multi-way Cameron–Gelbach–Miller cluster-robust inference.
4. **Honest empirical boundaries on training-free mitigation and adaptive routing:** Demonstrating model-dependent Visual-First prompt mitigation via formal Difference-in-Differences against a character-padded neutral control (`+5.67 pp`, Holm `p = 0.0027` on `Qwen3.5-9B` vs. `+1.00 pp`, `p = 0.49` on `Mistral-24B`) and establishing leak-free pre-retrieval risk and routing cost boundaries.

We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the manuscript and agree with its submission. All code, frozen manifests, audit registers, and reproducibility scripts are archived for peer review.

Thank you for your time and consideration.

Sincerely,

**[Corresponding Author Name]**  
*[Title, Department, Institution]*  
*[Email Address]*
