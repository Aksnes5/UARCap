# Cover Letter Draft (v2.0)

**[Date: December 2026]**

**To:** Editor-in-Chief  
**[Target Journal Name — e.g., Information Processing & Management / ACM Transactions on Multimedia Computing, Communications, and Applications / Expert Systems with Applications]**

**Subject:** Submission of Original Research Article — *Natural Retrieval Utility and Conflict Susceptibility in Video–Language Models*

Dear Editor-in-Chief,

We are pleased to submit our original empirical and diagnostic research manuscript, *"Natural Retrieval Utility and Conflict Susceptibility in Video–Language Models,"* for consideration for publication in **[Target Journal Name]**.

Retrieval augmentation is widely used to equip frozen video–language systems with external descriptions, while recent studies—including concurrent video claim-framing benchmarks such as *VisualTrust*—have shown that misleading text can override visual evidence even in high-accuracy models. A critical evaluation question, however, remains open for deployed retrieval-augmented video systems: **does a system's susceptibility under controlled textual conflict predict whether naturally retrieved descriptions from a large external video memory actually help or hurt on the same questions?**

Rather than proposing an incremental neural fusion module or a new conflict benchmark, our manuscript provides a tightly scoped, auditable empirical study centered on a single million-clip external video index (`VideoUFO`, `10K` to `1,091,712` clips) across two tasks and five frozen video–language architectures (`Video-LLaMA/EVCap-7B`, `Qwen3.8-27B-FP8`, `Qwen3.5-27B-FP8`, `Qwen3.5-9B`, and `Mistral-Small-3.2-24B-FP8`) under multi-way Cameron–Gelbach–Miller cluster-robust inference and zero new manual annotation:

1. **Access–utility divergence and zero-evidence net utility in a fixed captioner:** Expanding the strictly nested `VideoUFO` index from `10K` to `1.09M` clips replaces `99.4%–99.6%` of Top-1 candidates and raises Top-1 similarity monotonically without consistent fixed-budget PTB CIDEr gains (`0/72` adjusted contrasts significant), while matched zero-evidence controls on `MSR-VTT` confirm a modest net benefit at `k = 1` (`+1.40` points, five-test Holm `p = 0.0165`) reversing at `k = 7` (`−1.54` points).
2. **Same-question juxtaposition of natural retrieval and controlled conflict across five frozen systems:** Bridging the identical `1.09M`-clip index onto official `VidHalluc ACH` action questions (`n = 600` fixed observed cohort) reveals that natural retrieval net utility and controlled conflict susceptibility dissociate sharply. On the exact same `600` questions (each subtracting its own run-matched zero-evidence baseline), `Video-LLaMA/EVCap-7B` gains **`+10.17 pp`** under real Top-7 captions (`+8.68 pp` after excluding `93` items with literal action-string matches) while losing **`−19.00 pp`** under controlled conflict (paired three-way CGM separation `+29.17 pp`, Holm `p = 2.42×10⁻⁴³`). Across the four modern multi-frame models, natural Top-7 shifts remain small and non-significant (`−1.17` to `+0.17 pp`) while controlled conflict losses span `−1.83` to `−14.83 pp`.
3. **Full-cohort system heterogeneity and within-system robustness checks:** Across all `2,783` official questions (`62,341` independently verified raw predictions), conflicting text degrades every configuration (`−1.94` to `−16.78 pp`), two `Qwen3.5` systems sharing nearly identical zero-evidence accuracy (`94.75%` vs. `94.18%`) diverge by `+5.61 pp` (Holm `p = 9.11×10⁻²⁴`), and targeted decision-interface (`Qwen3.5-9B`) and cyclic option-permutation (`Video-LLaMA`) checks confirm that these losses persist beyond single scoring rules or choice orderings.

We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the manuscript and agree with its submission. Complete frozen manifests, raw prediction archives, independent CPU recomputation scripts, and provenance ledgers are archived for transparent peer review.

Thank you for your time and consideration.

Sincerely,

**[Corresponding Author Name]**  
*[Title, Department, Institution]*  
*[Email Address]*
