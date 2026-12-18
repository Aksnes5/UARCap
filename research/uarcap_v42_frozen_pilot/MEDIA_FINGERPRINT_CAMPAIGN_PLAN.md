# UARCap V4.2 Media Fingerprint Campaign Plan (CPU-Only, Outside 4-Hour GPU Clock)

- **Authoritative Protocol Addendum**: `9d583c91f669c0e80c4b7883c630a4bcbd4dbc35` (`SOURCE_ISOLATION_PROTOCOL_ADDENDUM.json`, SHA256 `8986a607492c679c2502494be9691d11ace627786f77acd6b808aca08ca44539`)
- **Parent Scientific Lock**: `1c42fe44fc86b7182aff144f4a84c0080066e52a` (`FROZEN_PILOT_DECISION.json`, SHA256 `0b76d93474c496a8263a8b3c9d88267d81bf8464eafff45ee60a64d9ec3d3363`)
- **Server Media Coverage Evidence**: `db8c33ceca63a92b70da3f96d2db1eeb07320d01` (`REAL_MEDIA_COVERAGE_REPORT.json`)
- **Current Authorization Status**: `cpu_campaign_authorized = false`, `execution_authorized = false`, `current_status = DATA_ISOLATION_BLOCKED`

## 1. Local Media Inventory (Zero Download Required)

| Dataset | Server Directory | Count | Disk Size | Role |
|---|---|---:|---:|---|
| VideoUFO Donors | `/home/bn/datasets/VideoUFO/videos/VideoUFO` | 1,091,712 `.mp4` | ~807 GiB | Donor pool (345,437 unique sources) |
| MSR-VTT Official | `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/datasets/MSRVTT-v2/videos` | 10,000 `.mp4` | ~6.3 GiB | Protected anchors (train 6,513 / val 497 / test 2,990) |
| Registered MSVD | Requires authoritative local manifest before issuing MSVD-scope pass | TBD | — | Unverified until manifest audited |

All 1,101,712 MSR-VTT + VideoUFO media files are already present locally (`missing = 0`). No downloads are permitted.

## 2. Clock Boundary & Resource Scheduling Discipline

- **Outside the 4-hour pilot GPU clock** (full extraction requires separate explicit `--authorize-cpu-campaign` after 1024-clip benchmark):
  1. Authoritative media manifest & full-file byte-stream SHA256
  2. 1024-clip duration-quartile stratified benchmark (`benchmark-fingerprints`, reusable shards)
  3. Full sharded Meta PDQ256 + byte SHA256 campaign (`extract-fingerprints`)
  4. Automatic scientific validation (`validate-fingerprints`)
  5. Wide (`6x26 + 4x25`, r=2, `<=29`) & Narrow (`8x32`, r=1, `<=15`) exact MIH indexing, monotonic temporal verification, transitive closure, and sealed isolation receipt (`run-pdq-isolation`)
- **Inside the continuous 4-hour pilot clock**:
  - Formal isolation bundle re-verification, frozen `128 + 8` cohort selection, `42-A` `100K -> 500K` chain build, asset validation, calibration, G1–G7 GPU acceptance, and 128-source / 1,792-generation pilot.
- **Zero interference with Old V3**:
  - Single-process low-priority CPU execution (`nice -n 19 ionice -c 3`), single-threaded decoding (`decode_threads=1`), GPU & hardware decoding disabled.
  - `OldV3HealthWatcher` inspects V3 heartbeat and free disk space every 60 seconds (strictly read-only) and pauses THIS campaign cleanly on alert or low disk (`< 20 GiB`); NEVER touches, pauses, or kills old V3.

## 3. Fingerprinting & Compact Storage Spec

- **Algorithm**: Exact Meta ThreatExchange PDQ256 (`media_pdq_fingerprint.py`: Rec.601 luma, 2-pass Jarosz box filter, 64x64 center decimation, exact 64x64 image-domain quality metric, 64x64->16x16 Type-II DCT, exact `dct16OriginalToFlipY` horizontal mirror, Torben lower median, big-endian 32-byte/64-hex; auto-uses native `pdqhash` if installed and records exact backend & FFmpeg/PyAV versions).
- **PTS-Aligned Sampling**: `n = max(8, ceil(2*D))`, target timestamps `(j + 0.5) * D / n`, nearest real frame (tie-break earlier PTS, dedup duplicate PTS). Keep `quality >= 50`. If `< 6` valid frames or `< 3` distinct orig hashes, resample ONCE at 8 Hz and merge; if still insufficient -> `UNCHECKED`.
- **Compact Binary Shards**: `.npz` (`orig_hashes[F,32]`, `mirror_hashes[F,32]`, `pts[F]`, `frame_idx[F]`, `quality[F]`, `clip_offsets[C+1]`) + `.meta.json` (~69 bytes/frame -> ~1–1.5 GiB total for ~15–20M frames across 1.1M clips). Atomic temp-write + `os.replace`, automatic resume, and automatic invalidation if file size or mtime changes.

## 4. Phased Server Execution Plan

1. **Phase A — 1024-Clip Duration-Quartile Benchmark** (`benchmark-fingerprints`, `SHA256('iso42|' + clip_id)`, 256/quartile): measures true single-process throughput, wall/CPU seconds, disk MB/s, and compact shard footprint; shards are reused directly by Phase C. Historical `24.4825h` estimate is NOT authorization.
2. **Phase B — Explicit CPU Campaign Cap Authorization**: User reviews `receipt_benchmark_fingerprints.json` and authorizes an explicit wall-hour cap (`--authorize-cpu-campaign`).
3. **Phase C — Automatic Scientific Validation** (`validate-fingerprints`): 200 stratified + 200 `D>=10s` subclip donors, 8 CPU ffmpeg transforms, 10,000 procedural true-negative pairs (`seed=421216`), 10,000 cross-source real-video alarm proxy, shuffled-frame stress test, Wilson 95% CIs, and hard frozen gates. Any gate failure halts (`VALIDATION_FAILED_HOLD`); zero threshold tuning or sample dropping.
4. **Phase D — Full Sharded Extraction & Transitive Closure** (`extract-fingerprints` + `run-pdq-isolation`): 100% brute-force MIH recall check, full exact + wide + narrow closure until fixed point, conservative suspect quarantine, and `42-A` component-atomic `100K -> 500K` feasibility audit.
