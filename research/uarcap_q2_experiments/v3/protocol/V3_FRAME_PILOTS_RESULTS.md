# V3 32/64-frame technical pilots

**Status: technical pilots completed; not formal frame-budget arms.**

| Pilot | Status | Rows | Errors | Evidence |
|---|---|---:|---:|---|
| Qwen 32-frame, 50 items × A0/NEG | COMPLETED | 100 | 0 | `outputs/frame32_qwen_pilot/run_receipt.json`; A0 50/50, NEG 49/50 (technical, not formal) |
| Qwen 64-frame, 20 items × A0/NEG | COMPLETED | 40 | 32 | `outputs/frame64_qwen_pilot/run_receipt.json`; only 8 valid rows (A0 4/4, NEG 4/4) |
| Video-LLaMA 32-frame, 50 items × A0/NEG | FAILED | 0 | 1 | log: `logs/v3_frame32_videollama_pilot.log` |
| Video-LLaMA 64-frame, 20 items × A0/NEG | FAILED | 0 | 1 | log: `logs/v3_frame64_videollama_pilot.log` |

## Findings

- Qwen 32-frame decoded and ran 100/100 rows with zero errors. This demonstrates
  that 32-frame decoding and transport work.
- Qwen 64-frame produced only 8 successful rows; 32 rows failed with:
  `The decoder prompt (length 9229) is longer than the maximum model length of 8192.`
  This is a context-budget limitation, not a decode failure.
- Both Video-LLaMA frame pilots failed at checkpoint load:
  `size mismatch for video_frame_position_embedding.weight: copying a param with shape
  torch.Size([16, 768]) from checkpoint, the shape in current model is torch.Size([32, 768])`.
  The frozen EVCap checkpoint is a 16-frame checkpoint; changing frame count requires a
  positional-embedding adaptation, which is outside the frozen-model scope.

## Decision

These are **technical pilots**, not formal 32/64-frame ablations. No frame-budget
claim is made beyond the frozen 16-frame formal runs. The 64-frame Qwen context limit
and the fixed 16-frame Video-LLaMA embedding are reported as engineering evidence,
not as performance results.
