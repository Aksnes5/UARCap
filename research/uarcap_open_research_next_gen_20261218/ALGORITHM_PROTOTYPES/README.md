# ALGORITHM_PROTOTYPES — Executable Prototypes & Automated Verification Suite

Executable pure-NumPy/SciPy prototypes for UARCap next-generation retrieval-augmented video captioning methods, built for deterministic CPU verification on Windows before any GPU spend on Ubuntu A6000.

## Scope & Scientific Honesty Notice

- **Synthetic mechanism benchmarks (`simulator.py`, `run_local_experiments.py` Exp 1–3)**: Controlled simulations modeling datastore scaling physics calibrated to UARCap V3/U0/P8A (growing rare-entity ceiling, scale-amplified bad-hub distractors, near-duplicate visual-aspect crowding, OOD modifier noise, and ~70–75% discrete beam deadzone). Synthetic results verify mathematical mechanics and relative scaling behavior — they are **NOT** real GPU captioning CIDEr scores on MSR-VTT `test2690` or VideoUFO FULL.
- **Analytical A6000 model (`a6000_resource_model.py`, Exp 4)**: Analytical compute/VRAM/latency projection calibrated to verified server asset registries (`992a6f90`), **NOT** measured GPU timings of the new methods.
- **Real compliant offline replay (`u0_compliant_replay.py`, Exp 5)**: Reads `U0_RECOVERED_ACTIONS.jsonl.gz` (`e3173ec2`, strictly MSR-VTT training videos `video1..video6512`, 3,972 unique sources, hard-asserting zero val/test contact). Offline single-slot action replay is **NOT** a substitute for end-to-end GPU evaluation.

## Modules

| File | Role |
|---|---|
| `simulator.py` | Multi-scale nested video-caption datastore simulator (`1K -> 5K -> 20K`) |
| `objectives.py` | `U_IDF`, risk-averse listwise KL, Set-DPO, exact Plackett-Luce & V4.2 antithetic involution |
| `sc_vrss.py` | **Candidate #1 (`SC-VRSS`)**: Static Hubness/Density Calibrator + Multi-Aspect Query Adapter + Concave Submodular Visual-Patch Coverage Selector |
| `vv_abg.py` | **Candidate #2 (`VV-ABG`)**: Identity-Anchored Visual-Verified Attention-Bias Gating (zero-init residual, KL-anchored) |
| `vc_dpp.py` | **Candidate #3 (`VC-DPP`)**: Visual-Conditioned Differentiable Determinantal Point Process + fast incremental Cholesky MAP-DPP |
| `baselines.py` | `Orig-TopK`, `Lexical-MMR`, `Static-Hubness`, `REPLUG-NLL`, and `V4.2-ECPL` |
| `a6000_resource_model.py` | Single RTX A6000 48 GiB VRAM, GPU-hour, and inference-latency model |
| `u0_compliant_replay.py` | Strictly compliant MSR-VTT train-only (`video1..6512`) 5-fold source-isolated U0 action replay |
| `run_local_experiments.py` | End-to-end reproducible runner saving `results/local_experiment_outputs.json` |
| `tests/test_algorithms.py` | 12 automated mathematical, finite-difference gradient, submodularity, identity-init, and compliance tests |

## Reproduction Commands

```powershell
$env:TEMP = "D:\Antigravity\tmp_open_res"
$env:TMP = "D:\Antigravity\tmp_open_res"
pytest -v tests/test_algorithms.py --basetemp="D:\Antigravity\tmp_open_res\pytest"
python run_local_experiments.py
```
