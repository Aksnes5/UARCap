# Video-LLaMA second-model technical pilot

**Status: TECHNICAL INTERFACE FAILED — no formal cross-model result claimed.**

- Model: `videollama_evcap_frozen_v08` (EVCap checkpoint + Video-LLaMA 7B Q-Former + Vicuna-7B-v1.3). See `V3_VIDEOLLAMA_MODEL_IDENTITY.md`.
- Pilot: first 100 items selected by lowest `item_id`, five conditions (A0/NEU/NEG/POS_EXTERNAL/POS_ORACLE_SELF), no evidence video.
- Actual run: stopped after **41 / 423 expected pilot rows**.
- Outputs: `outputs/videollama_smoke_100_forced/predictions.jsonl`.
- First attempt evidence retained: `outputs/videollama_smoke_100_forced/predictions_attempt1_a_bias.jsonl` (parser attempt).
- In the second attempt, the deterministic forced-choice next-token scorer selected **A for all 41 rows**. The model is a caption generator and did not follow the closed-form option instruction; free-generation produced captions, not letters.
- The pilot did not pass a valid MCQ interface. No formal 11,860-condition result is claimed.
- This is an engineering/model-interface limitation, not an official-truth result. Qwen remains the only model with formal V3 intervention results.

Next action if continued: either implement a validated option-text likelihood/scoring interface and re-run a fresh 100-item pilot, or use another existing native video QA model; do not report the A-biased outputs as cross-model evidence.
