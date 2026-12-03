# G2-CPU — Retrospective Paired Reanalysis of Frozen Track A & Track B Assets

> **Retrospective Governance Notice:** All results below are **retrospective descriptive reanalyses** of frozen UARCap outputs (0 new GPU inference; NOT pre-registered). Caption string changes, CIDEr score changes, and CIDEr gains/losses are reported separately. Neither CIDEr improvement nor X-CLIP similarity is interpreted as semantic factuality or relevance ground truth.

## 1. Track A `val497` Paired Breakdown (Caption String Change vs. CIDEr Change vs. Win/Loss)

| Contrast (A − B, $n=497$) | Mean $\Delta$ CIDEr | Caption String Changed | CIDEr Changed | CIDEr Improved | CIDEr Degraded | Str Changed & CIDEr Tied | $|\Delta|>10$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scale 10K->1.09M (D, k=3) | +0.83 | 197 (39.64%) | 196 (39.44%) | 105 (21.13%) | 91 (18.31%) | 1 | 123 (24.75%) |
| Scale 10K->1.09M (CF, k=3) | -1.25 | 201 (40.44%) | 200 (40.24%) | 87 (17.51%) | 113 (22.74%) | 1 | 124 (24.95%) |
| Scale 10K->1.09M (D, k=1) | +0.76 | 160 (32.19%) | 160 (32.19%) | 85 (17.1%) | 75 (15.09%) | 0 | 105 (21.13%) |
| Scale 10K->1.09M (D, k=7) | -0.11 | 246 (49.5%) | 245 (49.3%) | 113 (22.74%) | 132 (26.56%) | 1 | 144 (28.97%) |
| Ordering D vs CF (1.09M, k=1) | -1.20 | 138 (27.77%) | 138 (27.77%) | 64 (12.88%) | 74 (14.89%) | 0 | 85 (17.1%) |
| Ordering D vs CF (1.09M, k=3) | -0.25 | 174 (35.01%) | 173 (34.81%) | 85 (17.1%) | 88 (17.71%) | 1 | 114 (22.94%) |
| Ordering D vs CF (1.09M, k=7) | -0.73 | 202 (40.64%) | 200 (40.24%) | 94 (18.91%) | 106 (21.33%) | 2 | 123 (24.75%) |
| Budget D1 vs D7 (1.09M) | +2.75 | 255 (51.31%) | 254 (51.11%) | 144 (28.97%) | 110 (22.13%) | 1 | 164 (33.0%) |
| Budget CF1 vs CF7 (1.09M) | +3.21 | 253 (50.91%) | 253 (50.91%) | 137 (27.57%) | 116 (23.34%) | 0 | 156 (31.39%) |
| Conditional simple effect: text 3->7 at visual=3 (T7V3 - D3) | -1.45 | 196 (39.44%) | 195 (39.24%) | 90 (18.11%) | 105 (21.13%) | 1 | 117 (23.54%) |
| Conditional simple effect: visual 3->7 at text=3 (T3V7 - D3) | -0.12 | 14 (2.82%) | 14 (2.82%) | 8 (1.61%) | 6 (1.21%) | 0 | 8 (1.61%) |
| Conditional simple effect: text 3->7 at visual=7 (D7 - T3V7) | -1.29 | 188 (37.83%) | 187 (37.63%) | 82 (16.5%) | 105 (21.13%) | 1 | 118 (23.74%) |
| Conditional simple effect: visual 3->7 at text=7 (D7 - T7V3) | +0.04 | 18 (3.62%) | 18 (3.62%) | 7 (1.41%) | 11 (2.21%) | 0 | 8 (1.61%) |
| Joint 3->7 (D7 - D3) | -1.41 | 191 (38.43%) | 190 (38.23%) | 87 (17.51%) | 103 (20.72%) | 1 | 118 (23.74%) |
| In-domain MSR-VTT budget D7 - D1 | +1.82 | 206 (41.45%) | 205 (41.25%) | 103 (20.72%) | 102 (20.52%) | 1 | 120 (24.14%) |
| Cross-domain VideoUFO budget D7 - D1 | -2.75 | 255 (51.31%) | 254 (51.11%) | 110 (22.13%) | 144 (28.97%) | 1 | 164 (33.0%) |

### Corrected Attribution Boundaries for Track A `val497`
- **`T3V7 − D3` and `T7V3 − D3` are conditional simple effects** under fixed companion budgets (`text=3` and `visual=3`); unchanged caption fraction is **not** equated to a universal percentage causal contribution.
- **In-domain MSR-VTT (`D7 − D1`) vs. cross-domain VideoUFO (`D7 − D1`)** is an observational corpus contrast; opposite signs are not attributed exclusively to domain without controlling caption style, lexical distribution, and length.

## 2. Track A `test2690` Exact Generated-Caption String Change Rates ($n=2,690$)

| Contrast | $n$ | Caption String Changed | Caption String Identical |
|---|---:|---:|---:|
| A1 (T1V1) vs A0 (no-retrieval) | 2690 | 951 (35.35%) | 1739 (64.65%) |
| A7 (T7V7) vs A0 (no-retrieval) | 2690 | 1534 (57.03%) | 1156 (42.97%) |
| A1 (T1V1) vs A7 (T7V7) | 2690 | 1318 (49.0%) | 1372 (51.0%) |
| B7HQ (text=7, vis=3) vs B3 (text=3, vis=3) | 2690 | 1030 (38.29%) | 1660 (61.71%) |
| B7LQ (text=7, vis=3) vs B3 (text=3, vis=3) | 2690 | 1025 (38.1%) | 1665 (61.9%) |
| B7HQ vs B7LQ (both text=7, vis=3) | 2690 | 789 (29.33%) | 1901 (70.67%) |

## 3. Track A MSVD `test670` Per-Video CIDEr Win/Loss Breakdown (Raw Strings Not Bundled in CSV)

| Contrast ($n=670$) | Mean $\Delta$ CIDEr | CIDEr Improved | CIDEr Degraded | CIDEr Tied |
|---|---:|---:|---:|---:|
| MSVD D1 vs D7 | +14.80 | 243 (36.27%) | 115 (17.16%) | 312 (46.57%) |
| MSVD D1 vs D3 (in training range) | +4.94 | 131 (19.55%) | 80 (11.94%) | 459 (68.51%) |
| MSVD D3 vs D7 (extrapolation) | +9.86 | 179 (26.72%) | 92 (13.73%) | 399 (59.55%) |

## 4. Track B Natural Retrieval `R1 -> R3 -> R7` Item-Level Trajectories & X-CLIP Access Proxy ($n=600$)

| Frozen System | $A_0$ Right / Wrong | `R1` Net (R/H/T) | `R3` Net (R/H/T) | `R7` Net (R/H/T) | `R7` Top-1 Sim vs Repair $\rho$ ($p$) | `R7` Top-1 Sim vs Harm $\rho$ ($p$) |
|---|---|---|---|---|---|---|
| Video-LLaMA/EVCap-7B | 252/348 | +1.33 (39/31/70) | +6.00 (68/32/100) | +10.17 (94/33/127) | 0.1318 (0.0139) | -0.069 (0.2749) |
| Mistral-Small-3.2-24B-FP8 | 513/87 | +0.83 (22/17/39) | +1.17 (31/24/55) | +0.17 (28/27/55) | 0.1465 (0.1758) | -0.0731 (0.098) |
| Qwen3.5-9B | 578/22 | -0.33 (5/7/12) | -0.33 (5/7/12) | -0.83 (4/9/13) | 0.0186 (0.9346) | 0.004 (0.924) |
| Qwen3.5-27B-FP8 | 578/22 | -0.67 (1/5/6) | -0.67 (2/6/8) | -0.33 (2/4/6) | -0.1994 (0.3737) | -0.0579 (0.1644) |
| Qwen3.8-27B-FP8 | 586/14 | -0.17 (2/3/5) | -0.50 (2/5/7) | -1.17 (2/9/11) | -0.2532 (0.3825) | -0.0779 (0.0595) |
