# Missing, excluded, or non-redistributable assets

This is a complete audit handoff, not a copy of the video/model infrastructure.

## Deliberately not uploaded

- Full CaReBench/VidHalluc videos, model weights, Conda environments, features,
  indexes, frame images, and unrelated project data. They are not needed for CPU
  statistical recomputation or paper review.
- Any live API key, token, private SSH key, or credential.

## Known source gaps

1. **CapST raw judge responses/cache:** the adapted CapST run persisted per-item
   scores, a summary, progress, and the runner log, but not every raw LLM response
   in a separate raw-call JSONL. The per-item rows and log are included; the absence
   is recorded rather than reconstructed.
2. **ChatGPT web conversation:** no ChatGPT web export exists on this server; it was
   not fabricated or reconstructed.
3. **c357 full raw session:** encrypted because it contains a historical settings
   token; a redacted derivative is included. The key is held separately.
4. **32/64 frame images and feature tensors:** technical pilot receipts/logs are
   included, but raw frames/features are excluded as infrastructure.
5. **Historical VideoUFO feature/index binaries:** reports, retrieval records,
   manifests, logs, and predictions are included or indexed; multi-GB feature/index
   binaries are not.
6. **Some unrelated Claude sessions** under other project directories were not
   selected. The raw-session manifest records the selection rule and all selected
   files; it does not claim the server contained no other projects.

## Server locations for excluded assets

- Videos: `/home/bn/uarcap_q2_runtime/data/carebench/videos/`,
  `/home/bn/uarcap_q2_runtime/data/vidhalluc/videos/`
- Model weights: paths recorded in model receipts; not redistributed.
- VideoUFO features/indexes: `/home/bn/videoufo_research/features/`,
  `/home/bn/videoufo_research/indexes/`, `/home/bn/videoufo_research/embeddings/`
- c357 encryption key: `/home/bn/uarcap_q2_runtime/v3/HANDOFF_RAW_KEY_DO_NOT_UPLOAD.txt`

Do not upload the key or full videos/models to GitHub.
