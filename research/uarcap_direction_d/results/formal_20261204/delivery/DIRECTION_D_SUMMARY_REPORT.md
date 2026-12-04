# UARCap Direction D — Automated Analysis Summary (REAL_GPU_FORMAL_ANALYSIS)

- **Generated UTC:** `2026-12-04T16:44:24.786584+00:00`
- **Git SHA:** `42e2b63103fc62fc94ae2effe2f5556eb184768e`
- **Validation Passed:** `True`

## Track A — Captioning (MSR-VTT test2690, visual_topn=1)

| Contrast | Estimate (CIDEr) | SE | 95% Block-t CI | Holm-3 p |
|---|---:|---:|---|---:|
| `C1_A7_REAL_minus_A7_SWAP_COH` | -1.613 | 0.507 | [-2.617, -0.609] | 0.005572 |
| `C2_A7_SWAP_COH_minus_A7_SWAP_DISP` | -0.669 | 0.397 | [-1.455, +0.116] | 0.09762 |
| `C3_A7_SWAP_DISP_minus_A1` | -0.878 | 0.442 | [-1.752, -0.005] | 0.09762 |

- Additive identity `C1 + C2 + C3 == A7_REAL - A1` max residual: `2.84e-14`

## Track B — Video Action-Conflict QA (VidHalluc ACH shared600, 3 Models)

| Model | J1 (REAL−COH) | J2 (COH−DISP) | J3 (DISP−S1) | H2_EREAL | ΔNEU (REAL−COH) | ΔNEG (REAL−COH) |
|---|---:|---:|---:|---:|---:|---:|
| `videollama` | +0.417 pp | -1.000 pp | +0.500 pp | -0.083 pp | +4.000 pp | +4.417 pp |
| `mistral` | +2.417 pp | +0.333 pp | +1.750 pp | +4.500 pp | +0.750 pp | +3.167 pp |
| `qwen35_9b` | +1.667 pp | +0.750 pp | +0.583 pp | +3.000 pp | -1.000 pp | +0.667 pp |
