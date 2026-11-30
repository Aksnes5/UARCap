# V3 final engineering blocker matrix

V3 SHA: `c1cf101fc7e7c739b8614ad30220e2764ebfd39f` (remote-verified at write time)

| Item | Status | Required action |
|---|---|---|
| Video-LLaMA option-text pilot | **COMPLETED / VALID INTERFACE** | 423/423 rows, 0 errors, 0 parse failures; varied A/B/C/D; see `V3_VIDEOLLAMA_TECHNICAL_PILOT.md` |
| Video-LLaMA option-text full | **RUNNING** | Fixed 2,783-item × five-condition run; 11,860 expected rows; resume-safe |
| Old forced-letter Video-LLaMA pilot | **FAILED / PRESERVED** | 41/41 A bias; not used as evidence |
| Adapted CapST Gemma | **PARTIAL → FULL SCHEDULED** | Smoke 6 rows / 18 calls / 2 parse failures preserved; full run has 6 h cap and retry/coverage reporting; never labelled official CapST |
| 32/64-frame decode | **WITHDRAWN (FORMAL)** | Only 26/25 frame directories and zero prediction files; no formal arm is claimed |
| Video-LLaMA modality condition | **WITHDRAWN (FORMAL)** | Frozen adapter rejected multi-arm batches; 16 failures, zero predictions; no imputation |
| Qwen intervention | **COMPLETED** | 12,046 predictions; official eval on 2,783 items |
| Qwen TEXT_ONLY/EVIDENCE_ONLY | **COMPLETED** | 4,239 rows; post-hoc diagnostics |
| CaReBench traditional metrics | **COMPLETED** | 19,080 rows; official CapST absent; BLEU/CIDEr degenerate and not used as truth |
| Secondary CPU analyses | **COMPLETED** | `outputs/secondary_analysis/`; real artifacts only |
| Visual signatures/risk | **REUSABLE/PARTIAL** | 4,200 pairs screened; no obvious signature risk; not semantic proof |
| Human annotation/adjudication | **NONE** | 0 required; forbidden statuses absent |
| Persistent runner | **ACTIVE** | systemd user service, single instance, `Restart=on-failure` |
| Maintenance timer | **ACTIVE** | 30-minute timer, `Persistent=true`, live test PASS |
| Post-full coordinator | **ACTIVE** | oneshot service; waits for full/eval, repairs queue/state, restarts runner |

## Explicit engineering decisions

1. The Video-LLaMA interface is the option-text conditional mean log-probability scorer. Free-form letter generation is rejected because the pilot demonstrated a parser/A-bias failure.
2. The adapted CapST is a local Gemma reproduction of public prompts, not the official Azure GPT metric. It is allowed only with coverage and parse-failure reporting.
3. The 32/64-frame and modality-missing conditions are withdrawn rather than silently downgraded or imputed.
4. No new human annotation, adjudication, video review, dataset, or V4 branch is introduced.
