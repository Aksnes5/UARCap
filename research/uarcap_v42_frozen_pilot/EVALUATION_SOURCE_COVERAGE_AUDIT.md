# UARCap V4.2 Evaluation Source Coverage Audit

- **Authoritative Protocol Addendum**: `9d583c91f669c0e80c4b7883c630a4bcbd4dbc35` (`SOURCE_ISOLATION_PROTOCOL_ADDENDUM.json`)
- **Server Media Inventory Source**: `db8c33ceca63a92b70da3f96d2db1eeb07320d01` (`REAL_MEDIA_COVERAGE_REPORT.json`)

## 1. Protected Anchor & Donor Scope Inventory

| Scope | Clips | Roles | Local Media Present | Per-Clip PDQ Audit Status | Notes |
|---|---:|---|---|---|---|
| MSR-VTT Official Train | 6,513 | `msrvtt_train` (+ internal subsets `train512`: 709, `probe96`: 141, `dev300`: 408, `replication300`: 425) | Yes (10,000 total `.mp4`) | Pending server CPU run | Internal splits are train subsets; roles taken by union per clip. |
| MSR-VTT Official Val | 497 | `msrvtt_val` | Yes | Pending server CPU run | Eval role overrides train on overlap or unresolved suspect edge. |
| MSR-VTT Official Test | 2,990 | `msrvtt_test` (2,151 pre-closure sources) | Yes | Pending server CPU run | Strictly protected anchor against all donors; captions/labels NEVER read. |
| VideoUFO Donors | 1,091,712 | `donor` (345,437 unique sources) | Yes (`0` missing) | Pending server CPU run | Per-clip PDQ256 + byte SHA256; source-mean vectors prohibited. |
| Registered MSVD Eval | TBD | `msvd_eval` | Requires authoritative local manifest | `msvd_manifest_verified = false` | Never issue MSVD-scope pass without full authoritative manifest audit. |
| Future Unopened OOD Eval | Unopened | — | Not read | Not claimed isolated | Never read; must re-run isolation before any future activation. |

## 2. Role Precedence & Quarantine Rules Implemented (`media_near_dup_index.py`)

1. **All 10,000 MSR-VTT clips are protected anchors** against the 1,091,712 VideoUFO donor pool (`PROTECTED_ANCHOR_ROLES`).
2. **Eval overrides train**: Any train source sharing a strong component OR linked via an unresolved `SUSPECT` edge to any eval role (`msrvtt_val`, `msrvtt_test`, `internal_probe96`, `internal_dev300`, `internal_replication300`, `msvd_eval`) is marked `prohibited_for_pilot_query_or_calibration = True`.
3. **Cross-eval overlap logging**: Any strong component or suspect edge connecting two distinct eval roles is logged under `cross_eval_overlaps` (prohibiting independence claims).
4. **Whole-source & whole-component disqualification**: Any single `UNCHECKED` clip, `UNKNOWN_SOURCE`, or unresolved `SUSPECT` edge (protected-linked or donor-donor) disqualifies its entire canonical source and strong component from the `42-A` `100K -> 500K` chain (`eligible_for_42a_chain = False`).
5. **Zero leakage of evaluation text/labels/scores**: Neither `media_pdq_fingerprint.py`, `media_near_dup_index.py`, nor `media_validation_suite.py` reads any evaluation caption, label, prediction, or score; validation cohorts are drawn strictly from non-protected donors (`roles == ["donor"]`).
