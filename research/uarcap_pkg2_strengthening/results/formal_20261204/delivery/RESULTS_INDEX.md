# UARCap Package 2 — Automatic Delivery & Results Index

- **Generated UTC:** `2026-12-04T01:27:50.481026+00:00`
- **Git Commit SHA:** `5abffdc85b48ced8c19c66408a5b3f8b20ccfc5a`
- **Final Delivery Status:** **`COMPLETE_VERIFIED`**
- **Queue Status:** `COMPLETED`
- **Data Authenticity:** `REAL_GPU_EXPERIMENTAL_DELIVERY`

## 1. Per-Task Output Validation

| Task | Valid | Rows / Expected | Runtime Err | Valid Model Invalid/Tie | SHA-256 (prefix) | Note |
|---|---:|---:|---:|---:|---|---|
| `g1_T7V1` | `PASS` | 2990/2990 | 0 | 0 | `25e1767fceb6ee56` | OK |
| `g1_T1V7` | `PASS` | 2990/2990 | 0 | 0 | `733e9e0f19a0d9a7` | OK |
| `ereal_videollama` | `PASS` | 3600/3600 | 0 | 0 | `ae2c0b8607d1567a` | OK |
| `ereal_mistral` | `PASS` | 3600/3600 | 0 | 0 | `04e77af1bf188a84` | OK |
| `ereal_qwen35_9b` | `PASS` | 3600/3600 | 0 | 0 | `c3a75e740d3a273b` | OK |
| `ereal_qwen35_27b` | `PASS` | 3600/3600 | 0 | 0 | `f6624786581f9dd1` | OK |
| `ereal_qwen38` | `PASS` | 3600/3600 | 0 | 0 | `656decc5b1789bfa` | OK |

## 2. Independent Module Analysis Status

- **G1-2x2 Module:** `COMPLETED`
  - $n=2690$ (2004 clusters), text main = `-2.944` (Holm $p=4.45e-07$), visual main = `+0.009` (Holm $p=0.95$), interaction = `+0.434` (Holm $p=0.129$)
  - Outcome classification: `TEXT_CHANNEL_DOMINANT_VISUAL_BOUNDED_NULL`
- **E-Real Module:** `COMPLETED_ALL_5_MODELS`
  - Models analyzed (5/5): `videollama, mistral, qwen35_9b, qwen35_27b, qwen38`
  - `videollama`: H1 $\Delta_{\text{pack}}$ = `-18.25` pp (Holm $p=1.13e-30$), H2 $\Delta_{\text{dilute}}$ = `-0.08` pp (Holm $p=1$), H3 $\Delta_{\text{pos}}$ = `+4.50` pp
  - `mistral`: H1 $\Delta_{\text{pack}}$ = `-3.50` pp (Holm $p=0.000214$), H2 $\Delta_{\text{dilute}}$ = `+4.50` pp (Holm $p=0.00299$), H3 $\Delta_{\text{pos}}$ = `+0.00` pp
  - `qwen35_9b`: H1 $\Delta_{\text{pack}}$ = `-2.17` pp (Holm $p=0.00213$), H2 $\Delta_{\text{dilute}}$ = `+3.00` pp (Holm $p=0.00074$), H3 $\Delta_{\text{pos}}$ = `-0.67` pp
  - `qwen35_27b`: H1 $\Delta_{\text{pack}}$ = `-1.08` pp (Holm $p=0.0238$), H2 $\Delta_{\text{dilute}}$ = `+0.08` pp (Holm $p=1$), H3 $\Delta_{\text{pos}}$ = `+0.17` pp
  - `qwen38`: H1 $\Delta_{\text{pack}}$ = `-1.08` pp (Holm $p=0.0238$), H2 $\Delta_{\text{dilute}}$ = `-0.42` pp (Holm $p=1$), H3 $\Delta_{\text{pos}}$ = `-0.17` pp

## 3. Packaged Delivery Artifacts

- **Packaged Files:** `44`
- **SHA-256 Sums File:** `UARCAP_PKG2_RESULTS_20261204T012750Z_SHA256SUMS.txt`
- **Tarball File:** `UARCAP_PKG2_RESULTS_20261204T012750Z.tar.gz`
