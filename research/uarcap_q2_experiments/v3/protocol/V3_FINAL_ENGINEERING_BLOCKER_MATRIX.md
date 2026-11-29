# V3 final engineering blocker matrix

V3 SHA: `321efcdd331d84e76bac658651344d84e3eee94e`

| Item | Status | Required action |
|---|---|---|
| Video-LLaMA option-text pilot | RUNNING | 423-condition fixed pilot; then 2,783-item full chain if valid |
| Old forced-letter Video-LLaMA pilot | FAILED/PRESERVED | A-bias; not a formal result |
| Adapted CapST Gemma | PARTIAL | 6 rows / 18 calls / 2 parse fails; full not run; not official |
| 32/64-frame decode | BLOCKED | V2 decoder blockers; no silent downgrade |
| Video-LLaMA modality condition | MISSING | V2 condition failed; not fabricated |
| Qwen intervention | COMPLETED | 12,046 predictions; official eval 2,783 items |
| Qwen TEXT_ONLY/EVIDENCE_ONLY | COMPLETED | 4,239 rows; post-hoc diagnostics |
| CaReBench traditional metrics | COMPLETED | 19,080 rows; official CapST absent |
| Visual signatures/risk | REUSABLE/PARTIAL | Existing 2,622 clips, 4,200 pairs; risk sensitivity remains |
| Human annotation/adjudication | NONE | 0 required; forbidden statuses absent |
| Persistent runner | ACTIVE | systemd user service, single instance |
| Maintenance timer | ACTIVE | 30-minute timer, first manual run PASS |
