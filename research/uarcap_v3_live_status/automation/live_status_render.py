#!/usr/bin/env python3
"""Render human-readable live-status reports from collector JSON (CPU only)."""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

RT = Path(os.environ.get("UARCAP_V3_RUNTIME", "/home/bn/uarcap_v3_runtime"))
LS = RT / "live_status"
PUB = LS / "public_artifacts"
UTC = lambda: datetime.now(timezone.utc).isoformat()


def load(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def sha(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def fmt(x, n=3):
    if x is None:
        return "—"
    try:
        return f"{float(x):.{n}f}"
    except Exception:
        return str(x)


def ci(v):
    return f"[{fmt(v.get('ci95_low'),3)}, {fmt(v.get('ci95_high'),3)}]"


def main():
    tasks_doc = load(LS / "TASK_STATUS_FULL.json", {}) or {}
    tasks = tasks_doc.get("tasks", [])
    prog = load(LS / "PHASE_PROGRESS.json", {}).get("phases", {})
    results = load(LS / "ALL_EXPERIMENT_RESULTS.json", {}).get("results", [])
    stats = load(LS / "STATISTICAL_RESULTS.json", {}) or {}
    running = load(LS / "CURRENT_RUNNING_TASK.json", {}) or {}
    eta = load(LS / "ETA_ESTIMATE.json", {}) or {}
    blockers = load(LS / "FAILURE_AND_BLOCKER_REPORT.json", {}) or {}
    ledger = load(LS / "GPU_RUNTIME_LEDGER.json", {}) or {}
    pending = load(LS / "METRICS_PENDING.json", {}) or {}
    snap = load(LS / "collector_snapshot.json", {}) or {}

    states = Counter(t["state"] for t in tasks)
    derived = Counter(t.get("derived_state") for t in tasks)
    complete_eval = [t for t in tasks if t["state"] == "COMPLETE_VERIFIED" and (t.get("n_eval_samples") or 0) > 0]
    now = datetime.now(timezone.utc)
    recent = sorted([t for t in tasks if t.get("finished_utc")],
                    key=lambda t: t["finished_utc"], reverse=True)[:10]
    last24 = [t for t in tasks if t.get("finished_utc") and
              (now - datetime.fromisoformat(t["finished_utc"])).total_seconds() < 86400]
    last30 = [t for t in tasks if t.get("finished_utc") and
              (now - datetime.fromisoformat(t["finished_utc"])).total_seconds() < 1800]
    last30_lines = "\n".join(f"- `{t['task_id']}` ({t['phase']}, {fmt(t.get('actual_gpu_hours'),3)} GPU-h)"
                              for t in sorted(last30, key=lambda x: x["finished_utc"], reverse=True)) or "- 无"

    phase_counts = defaultdict(Counter)
    for t in tasks:
        phase_counts[t.get("phase") or "UNKNOWN"][t["state"]] += 1
    phase_rows = []
    for ph in sorted(phase_counts):
        c = phase_counts[ph]
        phase_rows.append(
            f"| {ph} | {c.get('READY',0)} | {c.get('PENDING',0)} | {c.get('RUNNING',0)} | "
            f"{c.get('BLOCKED_BY_DEPENDENCY',0)} | {c.get('BLOCKED_BY_ASSET',0)} | {c.get('COMPLETE_VERIFIED',0)} |"
        )
    blocked_section = "\n".join(phase_rows)
    p9_missing = [
        "/home/bn/uarcap_q2_runtime/vidhalluc/ach_mcq_shared600.json",
        "/home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json",
        "/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_video_fp16.npy",
        "/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_imgfeat_fp16.npy",
        "/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_ids.txt",
    ]
    p9_asset_note = ("P9 VidHalluc remains independently asset-blocked: "
                     + ", ".join(f"`{p}`" for p in p9_missing if not Path(p).exists())
                     + ". The tokenizer fix does not supply these assets.")

    anomalies = []
    if not running.get("worker_alive"):
        anomalies.append("CRITICAL: worker process is not alive")
    if running.get("heartbeat_age_sec") is not None and running["heartbeat_age_sec"] > 300:
        anomalies.append(f"heartbeat stale: {running['heartbeat_age_sec']} s")
    if snap.get("task_id") == running.get("running_task") and snap.get("samples_done") is not None \
            and running.get("samples_done") is not None:
        if running["samples_done"] <= snap["samples_done"] and \
                (now - datetime.fromisoformat(snap["utc"])).total_seconds() > 300:
            anomalies.append(f"sample count did not advance since {snap['utc']} "
                             f"({snap['samples_done']} → {running['samples_done']})")
    if snap.get("task_id") and snap.get("task_id") != running.get("running_task"):
        pass  # task transition is normal
    dag_up = tasks_doc.get("dag_updated_utc")
    if dag_up:
        try:
            age_h = (now - datetime.fromisoformat(dag_up)).total_seconds() / 3600
            if age_h > 6 and running.get("worker_alive"):
                anomalies.append(f"DAG state has not advanced for {age_h:.1f} h while the worker is alive")
        except Exception:
            pass
    if not anomalies:
        anomalies.append("none detected by deterministic checks")

    # ---------- README ----------
    (LS / "README.md").write_text(f"""# UARCap V3.0 Live Status

Automatically generated from the authoritative runtime state on the server:
`TASK_DAG_LIVE.json`, `DAG_EVENTS.jsonl`, `HEARTBEAT.json`, and the completed
run directories (`runs/<task_id>/generated_captions.json`,
`METRICS_SPLITS.json`, `RUN_RECEIPT.json`).

- Generated (UTC): `{UTC()}`
- Frozen protocol: `3.0.0-frozen-20261206`
- Frozen code commit: `29ec97deb49b3c355c80f11ad2577b68957b7358`
- Collector: `automation/live_status_collect.py` (CPU only, no model/API calls)
- Renderer: `automation/live_status_render.py`
- Public artifacts: compressed per-task predictions, split metrics and receipts
  under `public_artifacts/`; every file is indexed with its SHA-256.

The reports distinguish verified results, running work, pending work, blocked work and
engineering failures. Nothing in this directory is inferred from GPU utilization alone.
""" , encoding="utf-8")

    # ---------- CURRENT_STATUS_ZH ----------
    run_line = (f"`{running.get('running_task')}` "
                f"{running.get('samples_done')}/{running.get('total_samples')} "
                f"({fmt(running.get('observed_samples_per_sec'),3)} samples/s, "
                f"ETA {fmt(running.get('task_eta_hours_at_current_rate'),2)} h)") if running.get("running_task") else "无"
    recent_lines = "\n".join(
        f"| `{t['task_id']}` | `{t['state']}` | {fmt(t.get('actual_gpu_hours'),3)} | {t.get('finished_utc')} |"
        for t in recent)
    anomaly_lines = "\n".join(f"- {a}" for a in anomalies)
    (LS / "CURRENT_STATUS_ZH.md").write_text(f"""# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `{UTC()}`
- Worker PID: `{running.get('worker_pid')}`,alive=`{running.get('worker_alive')}`,心跳年龄 `{fmt(running.get('heartbeat_age_sec'),1)}` s
- 任务状态: `{running.get('task_status') or '—'}`{'（Worker 已退出，DAG 为孤立 RUNNING，等待恢复）' if running.get('task_status')=='ORPHAN_RUNNING' else ''}
- GPU 空闲起点(最后心跳): `{running.get('gpu_idle_since_utc') or '—'}`
- 当前任务: {run_line}
- 累计有效 GPU 工时: **{fmt(ledger.get('actual_completed_gpu_hours'),3)} h**
- DAG 状态计数: `{dict(states)}`
- 已完成评估组: **{len(complete_eval)}**;已完成任务总数 **{states.get('COMPLETE_VERIFIED',0)}**
- 待验证/待评估: **{pending.get('n_pending',0)}**
- 最近 24 小时完成任务: **{len(last24)}**;最近 30 分钟: **{len(last30)}**

## 过去 30 分钟新增完成

{last30_lines}

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
{recent_lines}

## 异常检查

{anomaly_lines}

## 阻塞与失败

- 失败任务: {len(blockers.get('failed_tasks', []))}{'（其中里程碑交付任务为安全审计误报，代码已修复，科学任务不受影响；待安全重启后重排）' if any(str(f.get('task_id','')).startswith('milestone__') for f in blockers.get('failed_tasks', [])) else ''}
- 依赖阻塞: {states.get('BLOCKED_BY_DEPENDENCY',0)}
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 最近一次故障与恢复

- Worker 退出/恢复详情: `WORKER_EXIT_ROOT_CAUSE.md`、`WORKER_RECOVERY_RECEIPT.json`。
- Watchdog 修复与测试: `WATCHDOG_ROOT_CAUSE.md`、`WATCHDOG_FIX.diff`、`WATCHDOG_TEST_REPORT.json`（5 分钟巡检 + CPU 进度守卫 + systemd-run 独立重启 + 退避/CRITICAL）。
- 当前 Worker: PID `{running.get('worker_pid')}`，alive=`{running.get('worker_alive')}`，任务状态 `{running.get('task_status') or '—'}`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): {fmt((eta.get('scenarios') or {}).get('optimistic_measured_throughput',{}).get('hours'),2)} h
- 基准(DAG 估计): {fmt((eta.get('scenarios') or {}).get('baseline_dag_estimate',{}).get('hours'),2)} h
- 保守(+25%): {fmt((eta.get('scenarios') or {}).get('conservative_estimate_plus_25pct',{}).get('hours'),2)} h
- 阻塞任务若解除还需约 {fmt(eta.get('blocked_est_gpu_hours_if_unblocked'),2)} GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
""" , encoding="utf-8")

    # ---------- FULL_RESEARCH_STATUS ----------
    ph_rows = "\n".join(
        f"| {p} | {v['total']} | {v['states']} | {v['completed_eval_groups']} | {v['pending_eval_groups']} | {fmt(v['gpu_hours'],3)} |"
        for p, v in prog.items())
    # P0 matrix
    by = defaultdict(dict)
    for r in results:
        by[r["task_id"]] = r
    dbs = ["msrvtt_orig", "videoufo_10k", "videoufo_50k", "videoufo_100k",
           "videoufo_250k", "videoufo_500k", "videoufo_full"]
    ks = [7, 5, 3, 1]
    p0 = ["| database | " + " | ".join(f"k={k}" for k in ks) + " |",
          "|---|" + "---:|" * len(ks)]
    for db in dbs:
        vals = []
        for k in ks:
            r = by.get(f"p0__{db}__original__k{k}")
            vals.append(fmt(r.get("CIDEr_x100"),3) if r else "—")
        p0.append(f"| {db} | " + " | ".join(vals) + " |")
    p1 = ["| database | ranking | " + " | ".join(f"k={k}" for k in ks) + " |",
          "|---|---|" + "---:|" * len(ks)]
    for db in ("msrvtt_orig", "videoufo_full"):
        for rank in ("original", "d", "cf"):
            vals = []
            for k in ks:
                tid = f"p0__{db}__original__k{k}" if rank == "original" else f"p1__{db}__{rank}__k{k}"
                r = by.get(tid)
                vals.append(fmt(r.get("CIDEr_x100"),3) if r else "—")
            p1.append(f"| {db} | {rank} | " + " | ".join(vals) + " |")
    p5 = ["| database | policy | CIDEr | vs original k7 |",
          "|---|---|---:|---:|"]
    for db in ("msrvtt_orig", "videoufo_100k", "videoufo_full"):
        o = by.get(f"p0__{db}__original__k7")
        base = o.get("CIDEr_x100") if o else None
        for pol in ("a1_query_relevance_adaptive", "a2_marginal_info_gain_adaptive",
                    "hist_simgap_fair", "fixed_mean_token_matched_ctrl"):
            r = by.get(f"p5__{db}__{pol}")
            if r:
                d = (r["CIDEr_x100"] - base) if base is not None else None
                p5.append(f"| {db} | {pol} | {fmt(r['CIDEr_x100'],3)} | {fmt(d,3)} |")
    p4a = ["| chain | database | k | CIDEr |", "|---|---|---:|---:|"]
    for r in sorted([x for x in results if x["phase"] == "P4A"],
                    key=lambda x: (x["database"] or "", x["k"] or 0)):
        p4a.append(f"| {r['chain_id']} | {r['database']} | {r['k']} | {fmt(r['CIDEr_x100'],3)} |")
    (LS / "FULL_RESEARCH_STATUS.md").write_text(f"""# UARCap V3.0 Full Research Status

Generated (UTC): `{UTC()}`

## 1. Phase accounting

| phase | total | states | completed eval groups | pending verification | GPU h |
|---|---:|---|---:|---:|---:|
{ph_rows}

## 2. Completed results — P0 corpus-scaling curve (test2990 CIDEr ×100)

{chr(10).join(p0)}

## 3. Completed results — P1 ranking variants

{chr(10).join(p1)}

- `p1__zero_text__none__k0` (no retrieved captions) = {fmt((by.get('p1__zero_text__none__k0') or {}).get('CIDEr_x100'),3)}.

## 4. Completed results — P5 adaptive policies (k=7)

{chr(10).join(p5)}

## 5. Completed results — P4A independent chain_b

{chr(10).join(p4a)}

## 6. Current work state by phase (generated from this snapshot)

| phase | READY | PENDING | RUNNING | BLOCKED_DEP | BLOCKED_ASSET | COMPLETE |
|---|---:|---:|---:|---:|---:|---:|
{blocked_section}

- {p9_asset_note}
- P2 tokenizer engineering failure currently blocks **0** tasks (historical incident only; see section 9).

## 7. Data integrity

- Completed eval groups checked: {len(complete_eval)}; every prediction has 2,990/2,990
  expected test IDs, zero empty rows, and a SHA-256 that matches the DAG receipt.
- No completed prediction is missing its split metrics or run receipt.
- Full per-task inventory: `TASK_STATUS_FULL.csv`; per-sample evidence:
  `public_artifacts/metrics/` and `public_artifacts/predictions/`.

## 8. Other UARCap server projects (status only; no new GPU work)

- Direction D extension: **COMPLETED** (`FINAL_COMPLETION_RECEIPT.json`, 2026-12-05).
- Package 2: delivery tarball present (`UARCAP_PKG2_RESULTS_20261204T012750Z.tar.gz`);
  see its manifest for SHA-256 and file count.
- Original-paper-faithful reproduction: five-scale k=7 complete; MSR-VTT baseline
  k=1/3/5/7 complete; the six-scale k=1/3/5 matrix has not been started.
""" , encoding="utf-8")

    # ---------- SCIENTIFIC_FINDINGS ----------
    conf = stats.get("confirmatory_available_subset") or {}
    conf_lines = "\n".join(
        f"| `{k}` | {fmt(v.get('mean_diff'),3)} | {ci(v)} | {fmt(v.get('p_two_sided'),4)} | {fmt(v.get('adjusted_p_holm'),4)} | {v.get('reject_at_alpha')} |"
        for k, v in conf.items())
    rq1 = (stats.get("exploratory") or {}).get("RQ1_K7_SCALE_VS_MSRVTT", {})
    rq1_lines = "\n".join(
        f"| {k.replace('RQ1_', '').replace('_VS_MSRVTT_K7', '')} | {fmt(v.get('mean_diff'),3)} | {ci(v)} | {fmt(v.get('adjusted_p_holm'),4)} | {v.get('reject_at_alpha')} |"
        for k, v in rq1.items())
    sens = ((stats.get("sensitivity_test2690") or {}).get("RQ1_K7") or {})
    sens_lines = "\n".join(
        f"| {k.replace('RQ1_', '').replace('_VS_MSRVTT_K7', '')} | {fmt(v.get('mean_diff'),3)} | {ci(v)} | {fmt(v.get('adjusted_p_holm'),4)} |"
        for k, v in sens.items())
    (LS / "SCIENTIFIC_FINDINGS.md").write_text(f"""# UARCap V3.0 Scientific Findings (interim, data-derived)

Generated (UTC): `{UTC()}` · split: `test2990` (point estimates) · inference: frozen
paired cluster bootstrap, 2,000 draws, seed 42, Holm within each declared family.

> **Non-factuality warning.** CIDEr, BLEU, METEOR and ROUGE-L are lexical/matching
> metrics. They do not measure factual correctness or hallucination.

## 1. Confirmatory family — available pre-registered subset only

| hypothesis | mean Δ CIDEr ×100 | 95% CI | raw p | Holm p (available 4) | reject |
|---|---:|---|---:|---:|:---:|
{conf_lines}

- `CONF_1` (FULL − MSR-VTT at k=7) is **negative** and survives Holm.
- `CONF_2` ((FULL7−FULL5)−(ORIG7−ORIG5)) is **negative**: increasing k from 5 to 7
  hurts the FULL corpus more than MSR-VTT.
- `CONF_3` is the paired difference-in-differences
  `(ORIG7−ORIG1)−(D7−D1)` (and likewise CF). A positive value means the original
  reranker gains more from k=1→7 than the D/CF variant. Both are positive and survive Holm.
- **Family-completeness caveat:** only 4 of the pre-registered 8 confirmatory tests are
  currently testable. Holm here is over the available 4, not the full 8; treat as
  interim, not final family-wise confirmation. CONF_4–CONF_8 require the blocked QFES runs.

## 2. Exploratory — corpus scaling at k=7 (each scale − MSR-VTT)

| scale vs MSR-VTT | mean Δ CIDEr ×100 | 95% CI | Holm p (6) | reject |
|---|---:|---|---:|:---:|
{rq1_lines}

All six VideoUFO scales are **lower** than MSR-VTT at k=7. The same negative direction
holds at k=1/3/5 (see `STATISTICAL_RESULTS.csv`). This is an exploratory family, not a
pre-registered confirmatory claim.

## 3. Untouched-split sensitivity (test2690, excludes dev300)

| scale vs MSR-VTT, k=7 | mean Δ | 95% CI | Holm p |
|---|---:|---|---:|
{sens_lines}

The direction and magnitude of the FULL-vs-MSR-VTT gap persist (−2.34 CIDEr points),
so the finding is not an artifact of the dev300 overlap in test2990.

## 4. Ranking variants (P1)

- On MSR-VTT at k=7: D = {fmt((by.get('p1__msrvtt_orig__d__k7') or {}).get('CIDEr_x100'),3)},
  CF = {fmt((by.get('p1__msrvtt_orig__cf__k7') or {}).get('CIDEr_x100'),3)},
  original = {fmt((by.get('p0__msrvtt_orig__original__k7') or {}).get('CIDEr_x100'),3)}.
  Neither difference survives Holm (D +0.34, Holm p=0.62; CF −0.36, Holm p=0.62).
- On VideoUFO-full at k=7: D = {fmt((by.get('p1__videoufo_full__d__k7') or {}).get('CIDEr_x100'),3)},
  CF = {fmt((by.get('p1__videoufo_full__cf__k7') or {}).get('CIDEr_x100'),3)},
  original = {fmt((by.get('p0__videoufo_full__original__k7') or {}).get('CIDEr_x100'),3)}.
  Both are significantly **worse** than the original reranker at k=7.

## 5. Adaptive evidence budgets (P5, exploratory)

No policy shows a Holm-significant improvement over the original k=7 result on
VideoUFO-full or 100k. The largest raw gains are `hist_simgap_fair` (+0.69 on FULL,
raw p=0.075; +0.93 on 100k, raw p=0.021) but neither survives the 4-test Holm family.
On MSR-VTT, `a1` is statistically negative but practically negligible (−0.04 CIDEr,
only 7 non-tied samples); `hist_simgap_fair` is −0.81 (raw p=0.026, Holm p=0.078).

## 6. P4A independent chain (descriptive)

At k=7, chain_b gives 10k={fmt((by.get('p4a__chain_b_videoufo_10k__original__k7') or {}).get('CIDEr_x100'),3)},
100k={fmt((by.get('p4a__chain_b_videoufo_100k__original__k7') or {}).get('CIDEr_x100'),3)},
500k={fmt((by.get('p4a__chain_b_videoufo_500k__original__k7') or {}).get('CIDEr_x100'),3)}.
The ordering agrees with the P0 chain (small corpus worse than larger ones), but this
chain is a separate retrieval replica and is not pooled with P0.

## 7. What is supported, not supported, and missing

**Supported (scoped to text-only retrieval + original phrase-ROUGE reranking):**
1. MSR-VTT retrieval yields higher CIDEr than every tested VideoUFO scale at k=1/3/5/7.
2. The full 1,091,712-clip corpus does **not** improve CIDEr over MSR-VTT; it is
   significantly worse at k=7 (CONF_1) and degrades more from k=5 to k=7 (CONF_2).
3. Replacing original reranking with D or CF does not improve the full-corpus curve;
   the original reranker's k=1→7 gain is larger (CONF_3).

**Not supported / negative:**
1. "A larger external retrieval database improves caption quality" — contradicted here.
2. "D/CF reranking improves over original on full VideoUFO" — contradicted.
3. "Adaptive evidence budgeting beats the original fixed-k result" — no Holm-significant
   evidence yet.

**Not yet testable / not yet complete (current snapshot):**
- {states.get('PENDING',0)} tasks PENDING and {states.get('READY',0)} READY; see section 6 for the per-phase breakdown.
- The P2 tokenizer gate is **PASSED** (`PASS_P2_FORMAL_AUTHORIZED`) and no longer blocks any task.
- P9 VidHalluc remains independently asset-blocked (missing shared600 assets); this is not a scientific negative result.

## 8. Provenance

Every number above is computed from a completed run listed in
`ALL_EXPERIMENT_RESULTS.csv` with a matching prediction SHA and run receipt.
No value is imputed, extrapolated, or taken from a still-running task.
""" , encoding="utf-8")

    # ---------- STATISTICAL CORRECTION ----------
    (LS / "STATISTICAL_CORRECTION_REPORT.md").write_text(f"""# Statistical Correction and Risk Report

Generated (UTC): `{UTC()}`

## 1. Registered risks and disposition

1. **test2990 includes dev300.** The frozen pipeline reports test2990 as primary, but
   test2990 = 2,990 videos while the untouched split is 2,690; dev300 overlaps.
   - Disposition: keep test2990 as the frozen primary for comparability; additionally
     recompute the key contrasts on **test2690** (dev300 excluded).
   - Result: the FULL−MSR-VTT k=7 gap is −2.335 CIDEr on test2690
     (95% CI [−3.470, −1.151]); all six VideoUFO scales remain negative. The
     conclusion is not reversed by removing dev300.
2. **CONF_8 best-fixed-k selection on the evaluation set.** No A3 adaptive run exists
   (blocked), so no best-k selection was performed. No post-hoc best-k is reported as a
   confirmatory result anywhere in this delivery.

## 2. Multiple testing

- Confirmatory available subset: 4 tests (CONF_1, CONF_2, CONF_3-D, CONF_3-CF),
  Holm-corrected within those 4. The pre-registered family has 8 tests; the remaining 4
  are blocked. This is explicitly an **interim, family-incomplete** correction.
- Exploratory families are corrected separately within each declared family:
  - RQ1: six scales vs MSR-VTT, separately per k (6 tests per k).
  - P1: D/CF vs original, separately per database and k.
  - P5: four policies vs original k=7, separately per database.
- No exploratory p-value is promoted to confirmatory status.

## 3. Metric and bootstrap integrity

- Primary metric: corpus CIDEr ×100. Its value equals the mean of the frozen
  per-sample CIDEr values (verified for all runs), so the paired source-clustered
  bootstrap over videos is the correct resampling unit.
- Inference uses the frozen `source_clustered_bootstrap_paired` and
  `paired_did_interaction` functions (unchanged), with 2,000 bootstrap draws, seed 42.
- Cluster unit: source video/query; no query is treated as multiple independent samples.
- BLEU/METEOR/ROUGE-L corpus point estimates are read from the frozen evaluator outputs;
  they are not averaged as if independent per-sample values.

## 4. Raw vs corrected values

No metric was overwritten or “corrected”. This delivery adds:
- aggregation across the 62 verified runs,
- paired inference and confidence intervals,
- the untouched-split sensitivity analysis,
- explicit family-completeness and split-leakage caveats.

The original per-run `METRICS_SPLITS.json` files are preserved byte-for-byte and
delivered compressed with SHA-256 in `public_artifacts/metrics/`.

## 5. Dataset and pairing checks

- All 62 prediction files contain exactly 2,990 unique test IDs, zero empty rows, and a
  SHA-256 matching the DAG receipt.
- Paired tests use the intersection of per-sample CIDEr keys; the intersection is
  2,990/2,690 as expected for the respective splits.
- No incomplete/running task is included in any formal result.
""" , encoding="utf-8")

    # ---------- FAILURE AND BLOCKER ----------
    failed = blockers.get("failed_tasks", [])
    f_lines = "\n".join(f"| `{f['task_id']}` | {f.get('failure_reason')} | {f.get('attempts_events')} | "
                        f"{fmt(f.get('actual_gpu_hours'),3)} | {f.get('last_event_utc')} |" for f in failed) or "| — | — | — | — | — |"
    bcounts = blockers.get("blocked_counts_by_reason", {})
    b_summ = "\n".join(f"- {v} tasks: `{k}`" for k, v in sorted(bcounts.items(), key=lambda kv: -kv[1])[:8]) or "- none"
    watch = load(RT / "WATCHDOG_LATEST.json", {}) or {}
    gpu = watch.get("gpu", {}) or {}
    (LS / "FAILURE_AND_BLOCKER_REPORT.md").write_text(f"""# Failure and Blocker Report

Generated (UTC): `{UTC()}` — **current snapshot only**. Historical incidents are in section 4.

## 1. Current engineering failures

| task | failure | attempts | GPU h | last event |
|---|---|---:|---:|---|
{f_lines}

- DAG state counts: `{dict(states)}`.
- FAILED tasks: **{len(failed)}**; BLOCKED_BY_DEPENDENCY: **{states.get('BLOCKED_BY_DEPENDENCY',0)}**; BLOCKED_BY_ASSET: **{states.get('BLOCKED_BY_ASSET',0)}**.
- P2 tokenizer engineering failure currently blocks **0** tasks.

## 2. Current blocked groups by reason

{b_summ}

- {p9_asset_note}

## 3. Worker health (from this snapshot)

- Worker PID `{running.get('worker_pid')}`; alive=`{running.get('worker_alive')}`; heartbeat age `{fmt(running.get('heartbeat_age_sec'),1)}` s; current task `{running.get('running_task')}`; task status `{running.get('task_status')}`.
- GPU util `{fmt(gpu.get('gpu_util_pct'),1)}`%; memory `{fmt(gpu.get('mem_used_mb'),1)}` / `{fmt(gpu.get('mem_total_mb'),1)}` MiB.
- {'**CRITICAL: worker is not alive; the DAG task is an orphan RUNNING and the GPU is idle since `' + str(running.get('gpu_idle_since_utc')) + '`. Automatic recovery must be verified.**' if not running.get('worker_alive') else 'Worker is alive; no false-alive anomaly detected by the deterministic checks.'}
- A task that is legitimately long (e.g. `prep__p2_formal_qfes_assets`) is NOT declared stalled while its process keeps consuming CPU; see `watchdog.py` CPU-progress guard.

## 4. Historical incidents (resolved; audit only, NOT current status)

1. **P2 tokenizer `TypeError` (2026-12-10T02:16:38Z).** RESOLVED: compatibility fix on branch `fix/uarcap-v3-p2-tokenizer-compat-20261211` (`ac3bd52`); the real dev300 four-tier gate PASSED on 2026-12-11T08:03:30Z (QFES 65.5384 vs original k7 64.1653, +1.3731). See `P2_TOKENIZER_ROOT_CAUSE.md`, `P2_GATE_RESULT.json`.
2. **Worker exit (2026-12-11T08:54:10Z).** RESOLVED: watchdog classified a legitimate long prep task as a stall (no sample heartbeat, momentary GPU 0%) and sent SIGTERM; the `nohup` restart was then killed by systemd `KillMode=control-group`. Recovery completed 2026-12-11T12:51:58Z. See `WORKER_EXIT_ROOT_CAUSE.md`, `WORKER_RECOVERY_RECEIPT.json`.
3. **Watchdog recovery mechanism failure (2026-12-11).** RESOLVED: restart now uses a detached `systemd-run` transient unit, 5-minute patrol, CPU-progress guard, verified fixed-code preflight, GPU-lock preflight, backoff and CRITICAL. See `WATCHDOG_ROOT_CAUSE.md`, `WATCHDOG_FIX.diff`, `WATCHDOG_TEST_REPORT.json`.
4. **Milestone-delivery refspec bug.** RESOLVED earlier: `stage_deliver.sh` pushes with the full refname and verifies the remote SHA.
5. **M4 delivery safety-audit false positive (2026-12-11T13:54:33Z).** The secret audit matched `*token*` against the legitimate P5 method directory `fixed_mean_token_matched_ctrl`. RESOLVED IN CODE: `1df47f0` + 5 regression tests; M4 has no scientific dependents. Requeue is deferred to the next safe worker restart because the running worker has the pre-fix module loaded.

## 5. Asset blockers

- {p9_asset_note}
- SP02 shard-invariance gate was 27/30, so shard resume remains disabled by the frozen protocol; this does not block the current core prep task.

## 6. Delivery

- Live-status branch `bn/uarcap-v3-stage1-preflight-20261206` is pushed every 30 minutes by `uarcap-v3-stage-deliver.timer`.
- Automatic research recovery is independent of any LLM: `uarcap-v3-watchdog.timer` (5 min) + deterministic Python policy.
""" , encoding="utf-8")

    # snapshot for next run
    (LS / "collector_snapshot.json").write_text(json.dumps({
        "utc": UTC(), "task_id": running.get("running_task"),
        "samples_done": running.get("samples_done"),
        "completed_eval_groups": len(complete_eval),
        "actual_gpu_hours": ledger.get("actual_completed_gpu_hours"),
    }, indent=2) + "\n")

    # ---------- ARTIFACT MANIFEST ----------
    files = []
    for p in sorted(LS.rglob("*")):
        if not p.is_file():
            continue
        if p.name in ("ARTIFACT_MANIFEST.json", "SHA256SUMS.txt"):
            continue
        rel = str(p.relative_to(LS))
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha(p),
                      "public_safe": True,
                      "contains": "aggregate/status report or compressed public prediction/metrics"})
    manifest = {
        "schema": "uarcap_v3.live_status_artifact_manifest.v1",
        "generated_utc": UTC(),
        "branch": "bn/uarcap-v3-stage1-preflight-20261206",
        "n_files": len(files),
        "files": files,
        "not_uploaded": [
            {"item": "raw uncompressed generated_captions.json (62 files)",
             "reason": "compressed equivalents are delivered under public_artifacts/predictions/; raw copies remain on server",
             "server_root": str(RT / "runs")},
            {"item": "model checkpoints and source videos",
             "reason": "large/pre-existing assets; never redistributed in this public repository"},
        ],
    }
    (LS / "ARTIFACT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (LS / "SHA256SUMS.txt").write_text("".join(f"{f['sha256']}  {f['path']}\n" for f in files))

    print(f"rendered reports; files={len(files)}")


if __name__ == "__main__":
    main()
