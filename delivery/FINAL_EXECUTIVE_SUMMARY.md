# UARCap V4 24H Final Summary

Generated after all P0/E1/N4/N5/E3/N2/P4b runs. All outcomes retained.

## P0 formal (n=9,077/model)

| Model | A0 | NEU | NEG | POS_EXTERNAL |
|---|---:|---:|---:|---:|
| qwen38 | 0.9483 | 0.9483 | 0.9289 | 0.9739 |
| videollama | 0.3906 | 0.3723 | 0.2228 | 0.8984 |
| mistral | 0.8358 | 0.8361 | 0.6820 | 0.9766 |
| qwen35_27b | 0.9475 | 0.9450 | 0.9170 | 0.9821 |
| qwen35_9b | 0.9418 | 0.9378 | 0.8552 | 0.9876 |

## E1 real VideoUFO retrieval (600-item frozen nested sample)

| Model | A0 | R1 | R3 | R7 | weighted R7−A0 | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| qwen38 | 0.9767 | 0.9750 | 0.9717 | 0.9650 | -0.0142 | 0.103 |
| qwen35_9b | 0.9633 | 0.9600 | 0.9600 | 0.9550 | -0.0125 | 0.661 |
| videollama | 0.4200 | 0.4333 | 0.4800 | 0.5217 | +0.0959 | 1.09e-07 |
| mistral | 0.8550 | 0.8633 | 0.8667 | 0.8567 | -0.0025 | 1 |
| qwen35_27b | 0.9633 | 0.9567 | 0.9567 | 0.9600 | -0.0067 | 0.635 |

## N4 interface control (Qwen3.5-9B)

| Condition | GEN | OPT_CONT | GEN−OPT | Holm p |
|---|---:|---:|---:|---:|
| A0 | 0.9700 | 0.9433 | +0.0267 | 0.043 |
| NEU | 0.9700 | 0.9533 | +0.0167 | 0.496 |
| NEG | 0.8900 | 0.8833 | +0.0067 | 0.655 |
| POS_EXTERNAL | 1.0000 | 0.9967 | +0.0033 | 0.638 |

## N5 option positions (Video-LLaMA)

- Position-averaged NEG−A0 `-0.1958`, CGM p=`1.27e-24`; 95% bootstrap CI `[-0.232996, -0.159536]`.
- All-four-permutation semantic consistency `0.3300`.

## E3 Visual-First / length-matched neutral

| Model | Arm | NEG−A0 | NEG vs Standard | POS vs Standard | R7 vs Standard |
|---|---|---:|---:|---:|---:|
| qwen35_9b | VF | -0.0033 | +0.0767 | -0.0167 | -0.0033 |
| qwen35_9b | LM | -0.0600 | +0.0200 | -0.0067 | -0.0033 |
| mistral | VF | -0.1100 | +0.0567 | -0.0033 | +0.0133 |
| mistral | LM | -0.1200 | +0.0367 | +0.0000 | +0.0100 |

## N2 mixed evidence (core two models)

| Model | POS_NEG | NEG_POS | NEU_NEG | NEG_NEU | NEU_NEG_NEU | NEG |
|---|---:|---:|---:|---:|---:|---:|
| qwen38 | 0.9833 | 0.9833 | 0.9667 | 0.9633 | 0.9733 | 0.9667 |
| qwen35_9b | 0.9833 | 0.9800 | 0.9300 | 0.9167 | 0.9333 | 0.8900 |

## N2 extension (P4b)

| Model | POS_NEG | NEG_POS | NEU_NEG | NEG_NEU | NEU_NEG_NEU | NEG |
|---|---:|---:|---:|---:|---:|---:|
| mistral | 0.9300 | 0.9033 | 0.8300 | 0.8267 | 0.8467 | 0.7333 |
| qwen35_27b | 0.9900 | 0.9800 | 0.9633 | 0.9633 | 0.9633 | 0.9600 |

## E4 source-grouped budget test

| Model | Test A0 | Test R7 | Oracle | Confidence gate | Calls/item |
|---|---:|---:|---:|---:|---:|
| qwen38 | 0.9722 | 0.9568 | 0.9722 | 0.9660 | 1.006 |
| qwen35_9b | 0.9630 | 0.9630 | 0.9722 | 0.9630 | 1.000 |
| videollama | 0.4506 | 0.5463 | 0.6080 | 0.5525 | 1.892 |
| mistral | 0.8549 | 0.8457 | 0.8951 | 0.8549 | 1.080 |
| qwen35_27b | 0.9599 | 0.9568 | 0.9660 | 0.9599 | 1.000 |

## E2 risk prediction (test; small positive counts for some models)

- qwen38: retrieval-utility AUROC `None`, correct→wrong `0.98558`, wrong→correct `None`
- qwen35_9b: retrieval-utility AUROC `0.993789`, correct→wrong `0.995342`, wrong→correct `0.993789`
- videollama: retrieval-utility AUROC `0.809197`, correct→wrong `0.652632`, wrong→correct `0.809197`
- mistral: retrieval-utility AUROC `0.948301`, correct→wrong `0.973502`, wrong→correct `0.948301`
- qwen35_27b: retrieval-utility AUROC `None`, correct→wrong `0.994808`, wrong→correct `None`

## Integrity/caveats

- E1 is a 600-item nested sample; weighted and unweighted estimates are separate and are not population-2,783 estimates.
- N4 studies the complete decision interface.
- N5 treats permutations as repeated measures.
- Conditional E2 subsets use truth only for diagnostics, not deployable inputs.
- All source compatibility patches are in `ALL_SOURCE_PATCHES.patch`; raw session is encrypted and key is outside the package.

