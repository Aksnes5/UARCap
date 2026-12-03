# Future Research Routes (Preserved — Strictly Unexecuted in UARCap v2.3 B+)

> **Governance Notice:** Per author authorization for **UARCap v2.3 B+**, this round delivers a complete, submission-ready B+ manuscript without opening new empirical tracks or running new experiments, GPU inference, human annotation, or formal statistical inference. The three research directions below were developed during multi-round independent scientific discussions and are preserved here as structured candidate plans requiring **separate explicit author approval** before any execution.

---

## Route C: Within-System Item-Level Co-Occurrence of Natural and Conflict Harms

1. **Core Research Question:** Within a single frozen model restricted to questions answered correctly under both runs' zero-evidence baselines ($\Aznat = 1$ and $\Azctrl = 1$), do harms introduced by naturally retrieved VideoUFO captions ($1 \to 0$ under $R_7$) concentrate on the same items that flip wrong under targeted single-sentence textual conflict ($1 \to 0$ under $\mathrm{NEG}$)?
2. **Minimum Required Data & Existing Assets:** Existing frozen item-level raw prediction archives for the shared $n = 600$ VidHalluc ACH cohort (`E1` natural runs and `P0` controlled runs) across the 5 frozen systems; zero new GPU inference required.
3. **Key Feasible Candidates & Sparsity Constraints:**
   - **Primary informative candidate:** `Video-LLaMA/EVCap-7B` ($n_{\Aznat=1} = 252$, $R_7$ harms $= 33$, $\mathrm{NEG}$ harms $= 120$).
   - **Secondary marginal candidate:** `Mistral-Small-3.2-24B-FP8` ($n_{\Aznat=1} = 513$, $R_7$ harms $= 27$, $\mathrm{NEG}$ harms $= 94$; note 2/600 cross-run $A_0$ differences).
   - **Severe event-sparsity models:** `Qwen3.5-9B` ($R_7$ harms $= 9$), `Qwen3.5-27B-FP8` ($R_7$ harms $= 4$), and `Qwen3.8-27B-FP8` ($R_7$ harms $= 9$), where joint co-occurrence cells and effective cluster support are very sparse.
4. **Statistical Risks & Methodological Constraints:**
   - Must condition cleanly on the two-run shared-$A_0$-correct stratum and apply cluster-robust inference over shared query sources (554 partitions) and Top-1 VideoUFO clips (507 clips).
   - Even a statistically precise within-model association on Video-LLaMA cannot establish cross-system predictability, statistical independence across architectures, or natural conflict prevalence.
5. **Estimated Cost:** Zero GPU inference; low CPU engineering cost (1 standalone audited script + preregistered analysis spec).
6. **Expected Paper-Level Value:** Adds an item-level overlap diagnostic complementary to marginal flip totals (`127/600` vs. `126/600` on Video-LLaMA), strengthening reviewer-facing depth if requested during major revision or follow-up study.
7. **Status in v2.3 B+:** **STRICTLY UNEXECUTED.** Mentioned only as a single explicit future-work sentence in Main Section 6.2 (Limitation #3); zero co-occurrence claims appear in the manuscript.
8. **Trigger Conditions for Future Authorization:** Author initiates a post-B+ strengthening sprint or journal reviewers specifically request item-level overlap between natural and conflict harms.

---

## Route E: Six-Condition Controlled Evidence-Packet Design (Bridging Packet Mismatch)

1. **Core Research Question:** How much of the observed behavioral gap between natural Top-7 VideoUFO retrieval and single-sentence controlled $\mathrm{NEG}$ conflict is attributable to packet structure (caption count $k=1$ vs. $k=7$, length, formatting, and relevance mixture) versus semantic contradiction polarity?
2. **Minimum Required Data & Existing Assets:** New controlled prompt construction over the shared VidHalluc ACH questions spanning six matched packet conditions (e.g., 1-sentence natural Top-1, 7-sentence natural Top-7, 1-sentence $\mathrm{NEG}$, 1-sentence $\mathrm{NEU}$, 7-sentence length-matched $\mathrm{NEU}$+1$\mathrm{NEG}$ mixture, and 7-sentence all-$\mathrm{NEU}$ control) across the 5 frozen systems (plus token-matched prompt controls).
3. **Key Feasible Candidates & Sparsity Constraints:** All 5 frozen systems (`Video-LLaMA/EVCap-7B`, `Mistral-24B`, `Qwen3.5-9B`, `Qwen3.5-27B`, `Qwen3.8-27B`); requires GPU inference access to frozen checkpoints and identical frame-decoding pipelines.
4. **Statistical Risks & Methodological Constraints:**
   - Must preregister contrast families, preserve identical query-frame decoding (ideally verifying decoded pixel hashes as well as frame indices), and control for tokenizer-level token counts rather than whitespace character counts.
   - Multi-way cluster-robust inference required across query sources and external evidence sources.
5. **Estimated Cost:** Moderate GPU inference cost (6 conditions × 600–2,783 items × 5 models) + manifest/prompt engineering and audit.
6. **Expected Paper-Level Value:** Directly resolves Limitation #2 (non-comparable natural vs. controlled evidence packets), enabling causal attribution between packet length/distractor dilution and direct action contradiction; strong candidate for top-tier venue follow-up.
7. **Status in v2.3 B+:** **STRICTLY UNEXECUTED.** Zero new GPU runs or prompt conditions were created in v2.3 B+.
8. **Trigger Conditions for Future Authorization:** Author approves a GPU-backed scientific strengthening phase targeting SCI Q1 / top-tier multimodal venues.

---

## Route F: Natural Retrieval Relevance, Conflict Prevalence, and Human/Audited Ground-Truth Grading

1. **Core Research Question:** In natural million-clip VideoUFO retrieval ($R_1, R_3, R_7$) over VidHalluc ACH (and/or MSR-VTT captioning), what fraction of retrieved external captions are visually relevant, neutral/irrelevant, or genuinely contradictory to the query video, and how do model repair/harm rates stratify across audited evidence quality?
2. **Minimum Required Data & Existing Assets:** Human annotation protocol (or calibrated multi-annotator audit with inter-annotator agreement $\kappa$) over a stratified sample of `(query video, Top-k VideoUFO captions)` pairs, requiring access to the actual VidHalluc query video files and VideoUFO retrieved captions.
3. **Key Feasible Candidates & Sparsity Constraints:** Applicable to both Track A (MSR-VTT val497 / test2690 subset) and Track B (VidHalluc shared-600 cohort, especially items exhibiting $0\to 1$ repairs and $1\to 0$ harms on Video-LLaMA and Mistral-24B).
4. **Statistical Risks & Methodological Constraints:**
   - Requires blinded dual-annotator grading (annotators blinded to model predictions and outcomes) with preregistered taxonomy (supporting / neutral / conflicting / ambiguous) and verified inter-rater reliability.
   - Must avoid LLM-as-a-judge circularity or uncalibrated automated factuality proxies.
5. **Estimated Cost:** High human-annotation cost + video hosting/inspection tooling (no local VidHalluc video frames are currently bundled in the lightweight submission workspace).
6. **Expected Paper-Level Value:** Directly addresses Limitation #2 (unverified natural captions) and Limitation #6 (automatic lexical metrics / behavioral-only scope), establishing true natural conflict prevalence and enabling precision-recall analysis of real-world multimodal retrieval errors.
7. **Status in v2.3 B+:** **STRICTLY UNEXECUTED.** Zero human annotation or adjudication was conducted in v2.3 B+.
8. **Trigger Conditions for Future Authorization:** Author allocates annotation budget and local video assets for an expanded follow-up study or major journal revision.
