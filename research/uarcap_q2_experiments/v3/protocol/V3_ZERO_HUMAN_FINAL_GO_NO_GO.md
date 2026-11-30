# V3 zero-human final GO / NO-GO

**Status: `V3_ZERO_HUMAN_MACHINE_EXECUTION_COMPLETE`**
Generated: 2026-11-30T00:45:46.225554+00:00

| Item | State |
| --- | --- |
| New human annotations | **0** |
| Human adjudication required | **0** |
| User video review required | **0** |
| VidHalluc Qwen formal predictions | 2783 evaluated items |
| VidHalluc Video-LLaMA formal predictions | 2783 evaluated items |
| CaReBench traditional metric rows | 19080 |
| Local adapted CapST smoke | COMPLETED (not official CapST) |
| Local adapted CapST full | 6360 rows (8 parse failures; not official CapST) |
| Text-only/evidence-only diagnostics | uarcap_q2_v3.text_only_diagnostics.summary.v1 |
| Secondary CPU analyses | uarcap_q2_v3.secondary_analyses.v1 |
| V3 task counts | {'COMPLETED': 19, 'FAILED': 2, 'SKIPPED': 1} |
| Figures | GENERATED_FROM_REAL_RESULTS |

## Decision

The machine evidence is valid for the completed tasks only. Formal completion treats the four bounded 32/64-frame pilots as non-formal (`TECHNICAL_PILOT_NOT_FORMAL`); their failures are preserved in `V3_FRAME_PILOTS_RESULTS.md` and do not invalidate formal results. No human annotation is required or permitted as a gate.
