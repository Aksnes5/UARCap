# Data and Code Availability Statements

## Data Availability Statement
All benchmark video datasets used in this study are publicly available third-party datasets:
- **MSR-VTT** (Xu et al., 2016) and **MSVD** (Chen & Dolan, 2011) are established public video captioning benchmarks.
- **VideoUFO** (Wang & Yang, 2025) metadata and brief captions are used under the CC BY 4.0 license declared in its official dataset card (revision `9ec8b5d`); raw third-party YouTube video streams are not redistributed.
- **CaReBench** (Xu et al., 2026) annotations and reference captions (`R-Full` and `R-Short`) are obtained from the official public benchmark release.
- **VidHalluc** (Li et al., 2025) Action Hallucination (`ACH`) video clips, official multiple-choice questions (`ach_mcq.json`), and ground-truth action labels are obtained from the official public benchmark release.

Frozen sample manifests (`VIDHALLUC_CLEAN_MANIFEST.jsonl`, SHA-256 `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`; `E1_MANIFEST.jsonl`, `E3_MANIFEST.jsonl`, `N2_MANIFEST.jsonl`, `N4_MANIFEST.jsonl`, `N5_MANIFEST.jsonl`), integrity checksums (`SHA256SUMS`), evaluated statistical summaries, and complete raw prediction archives across all five models are archived across pinned repository commits:
- `22,393` V3 Clean raw predictions (`Qwen3.8-27B-FP8`, `Video-LLaMA/EVCap-7B`): commit `659b1ca098f287f01d7521de2cbb11383fe4f131`.
- `39,948` expansion-model raw primary and no-video predictions (`RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8`, `Qwen/Qwen3.5-27B-FP8`, `Qwen/Qwen3.5-9B`; `121/121` archive checksums verified; combined **`62,341/62,341`** primary raw rows independently audited on CPU): branch `antigravity/uarcap-final-p0-raw-evidence-supplement`, commit `fca8fe47aa52b7b5b553b2f545f1ec06a1df4fda`.
- `25,800` bridge, control, mitigation, and routing raw predictions (`174/174` archive checksums verified): branch `antigravity/uarcap-v4-24h-final-results`, commit `139e501a16b2d158216d75ed7ae6122c0983d962`.

Encrypted raw agent execution logs are retained without decryption keys in the public repository to protect host environment metadata. No new human-subjects data or manual video annotations were collected.

## Code Availability Statement
All experimental protocols, anti-leakage gate validators, retrieval indexing and query adapters, model inference runners, source patches, independent CPU statistical recomputation scripts (`cgm_stats_lib.py`, `run_full_v4_independent_audit.py`, `recompute_all_62341_p0_raw.py`), regression tests (`test_v4_audit_regressions.py`), figure-generation scripts, and manuscript consistency checkers are archived in the project repository (`https://github.com/Aksnes5/UARCap`, final `v1.1` author-review branch `antigravity/uarcap-final-v1.1-author-review`; preserved `v1.0` commit `3c03c588890f6748bb44925e9114a492a28e0b00`; P0 raw supplement commit `fca8fe47aa52b7b5b553b2f545f1ec06a1df4fda`; V4 evidence commit `139e501a16b2d158216d75ed7ae6122c0983d962`; V3 Clean delivery commit `659b1ca098f287f01d7521de2cbb11383fe4f131`; historical asset handoff commit `61d550a51a08032bec175fff07060b3fb9675332`). Model weights (`Video-LLaMA/EVCap-7B`, `Vicuna-7B-v1.3`, `X-CLIP`, `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-27B-FP8`, `Qwen/Qwen3.8-27B-FP8`, `RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8`) are publicly released by their respective authors and are not redistributed.
