#!/usr/bin/env python3
"""Deterministic CPU-only live status auditor for the UARCap V3.0 run.

Reads only authoritative runtime state (DAG state, event log, heartbeat, run
assets) and completed task outputs.  Never touches the GPU, never starts or
signals the worker, and never calls external/model APIs.

Outputs (atomic writes) into <runtime>/live_status/:
  TASK_STATUS_FULL.json / .csv
  PHASE_PROGRESS.json
  ALL_EXPERIMENT_RESULTS.json / .csv
  STATISTICAL_RESULTS.json / .csv
  METRICS_PENDING.json
  CURRENT_RUNNING_TASK.json
  GPU_RUNTIME_LEDGER.json
  ETA_ESTIMATE.json
  FAILURE_AND_BLOCKER_REPORT.json
  EVIDENCE_INDEX.json
  COLLECTOR_STATUS.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

RT = Path(os.environ.get("UARCAP_V3_RUNTIME", "/home/bn/uarcap_v3_runtime"))
REPO = Path(os.environ.get("UARCAP_V3_REPO", "/home/bn/UARCap_v3_repo"))
OUT = RT / "live_status"
CACHE = OUT / "statistics_cache.json"
SNAP = OUT / "collector_snapshot.json"
N_BOOT = int(os.environ.get("UARCAP_BOOTSTRAP", "2000"))
PRIMARY_SPLIT = "test2990"
SENSITIVITY_SPLIT = "test2690"
SCALES = ["videoufo_10k", "videoufo_50k", "videoufo_100k",
          "videoufo_250k", "videoufo_500k", "videoufo_full"]
KS = [7, 5, 3, 1]

sys.path.insert(0, str(REPO / "research" / "uarcap_query_guided_selection" / "src"))

UTC = lambda: datetime.now(timezone.utc).isoformat()


def load(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def sha256_file(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(name: str, obj: Any):
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(OUT / name)


def write_csv(name: str, rows: list[dict], fields: list[str]):
    tmp = OUT / (name + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})
    tmp.replace(OUT / name)


def read_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}


def event_index(events_path: Path) -> dict[str, dict]:
    idx: dict[str, dict] = {}
    if not events_path.exists():
        return idx
    for line in events_path.read_text(errors="replace").splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        tid = e.get("task_id")
        if not tid:
            continue
        cur = idx.setdefault(tid, {"first_utc": e.get("utc"), "last_utc": e.get("utc"),
                                   "events": Counter(), "attempts": 0})
        cur["last_utc"] = e.get("utc") or cur["last_utc"]
        cur["events"][e.get("event", "?")] += 1
        if e.get("event") == "TASK_STARTED":
            cur["attempts"] += 1
    return idx


def phase_purpose(phase: str) -> str:
    return {
        "STAGE0": "Single GPU scientific preflight (SP00-SP10 core gate)",
        "PREP": "Frozen retrieval/reranking asset preparation",
        "P0": "Original-paper reranking corpus-scaling curve (MSR-VTT vs 6 nested VideoUFO scales)",
        "P1": "Ranking-method comparison (D, CF) against original reranking",
        "P2": "QFES formal 6-condition evidence-filter grid",
        "P3": "Cross-scale QFES transfer",
        "P4A": "Independent nested-corpus chain replication (chain_b)",
        "P4B": "Extended independent nested-corpus chains",
        "P5": "Adaptive evidence-budget policies and matched controls",
        "P6": "Cross-gating fusion experiments",
        "P7": "MSVD in-domain replication",
        "P8A": "Evidence redundancy controlled probe",
        "P8B": "Observational stratified redundancy analysis",
        "P9": "VidHalluc factual-hallucination shared600 evaluation",
        "P10": "Extended D/CF ranking curves",
        "DELIVERY": "Milestone packaging and Git delivery",
        "FINAL": "Final unified statistics/report",
    }.get(phase, phase)


def collect_task_status() -> tuple[list[dict], dict]:
    dag = load(RT / "TASK_DAG_LIVE.json", {}) or {}
    tasks = dag.get("tasks", [])
    ev = event_index(RT / "DAG_EVENTS.jsonl")
    expected = read_ids(Path("/home/bn/videoufo_research/manifests/msrvtt_test2990.tsv"))
    out = []
    ledger = []
    for t in tasks:
        tid = t["task_id"]
        cfg = t.get("config", {}) or {}
        run_dir = RT / "runs" / tid
        pred = run_dir / "generated_captions.json"
        metrics_p = run_dir / "METRICS_SPLITS.json"
        receipt_p = run_dir / "RUN_RECEIPT.json"
        state = t.get("state")
        derived = state
        val = {"n_rows": None, "n_unique_ids": None, "n_missing_expected": None,
               "n_empty": None, "sha256": None, "metrics_present": metrics_p.exists(),
               "receipt_present": receipt_p.exists(), "prediction_present": pred.exists()}
        metrics_all = {}
        if pred.exists() and state in ("COMPLETE_VERIFIED", "FAILED", "RUNNING"):
            try:
                data = json.loads(pred.read_text())
                ids = [str(x.get("image_name") or x.get("video_id")) for x in data]
                val["n_rows"] = len(data)
                val["n_unique_ids"] = len(set(ids))
                val["n_missing_expected"] = len(expected - set(ids)) if expected else None
                val["n_empty"] = sum(1 for x in data if not str(x.get("prediction", "")).strip())
                val["sha256"] = sha256_file(pred)
            except Exception as e:
                val["read_error"] = str(e)
        if metrics_p.exists():
            md = load(metrics_p, {}) or {}
            for sp, mv in (md.get("splits") or {}).items():
                metrics_all[sp] = {k: mv.get(k) for k in
                                   ("CIDEr", "CIDEr_x100", "Bleu_1", "Bleu_2", "Bleu_3",
                                    "Bleu_4", "METEOR", "ROUGE_L", "n_queries")}
        if state == "COMPLETE_VERIFIED" and t.get("n_eval_samples", 0) > 0:
            ok = bool(val["prediction_present"] and val["n_rows"] == t.get("n_eval_samples")
                      and val["n_unique_ids"] == t.get("n_eval_samples")
                      and (val["n_missing_expected"] in (0, None))
                      and val["n_empty"] == 0 and val["metrics_present"])
            if not ok:
                derived = "COMPLETED_PENDING_VERIFICATION"
        evi = ev.get(tid, {})
        row = {
            "task_id": tid,
            "phase": t.get("phase"),
            "phase_purpose": phase_purpose(t.get("phase", "")),
            "task_purpose": (f'{phase_purpose(t.get("phase", ""))} | db={cfg.get("database")} '
                             f'ranking={cfg.get("ranking")} k={cfg.get("k")} '
                             f'filter={cfg.get("filter_method")} policy={cfg.get("adaptive_policy")} '
                             f'chain={cfg.get("chain_id")}'),
            "task_type": t.get("task_type"),
            "state": state,
            "derived_state": derived,
            "milestone_stage": t.get("milestone_stage"),
            "priority_tier": t.get("priority_tier"),
            "priority_rank": t.get("priority_rank"),
            "is_extended_pool": t.get("is_extended_pool"),
            "depends_on": ";".join(t.get("depends_on") or []),
            "database": cfg.get("database"),
            "ranking": cfg.get("ranking"),
            "k": cfg.get("k"),
            "filter_method": cfg.get("filter_method"),
            "adaptive_policy": cfg.get("adaptive_policy"),
            "chain_id": cfg.get("chain_id"),
            "model_config_id": cfg.get("config_id"),
            "n_eval_samples": t.get("n_eval_samples"),
            "started_utc": t.get("started_utc"),
            "finished_utc": t.get("finished_utc"),
            "last_event_utc": evi.get("last_utc"),
            "event_count": sum(evi.get("events", {}).values()) if evi else 0,
            "attempts_dag": t.get("attempts"),
            "attempts_events": evi.get("attempts"),
            "actual_gpu_hours": t.get("actual_gpu_hours"),
            "wall_hours": (round((datetime.fromisoformat(t["finished_utc"]) - datetime.fromisoformat(t["started_utc"])).total_seconds()/3600, 4)
                           if t.get("finished_utc") and t.get("started_utc") else None),
            "est_gpu_hours": t.get("est_gpu_hours"),
            "actual_cpu_hours": t.get("actual_cpu_hours"),
            "failure_reason": t.get("failure_reason"),
            "blocked_reason": t.get("blocked_reason"),
            "scientific_gate": t.get("scientific_gate"),
            "output_validation": t.get("output_validation_result"),
            "prediction_path": str(pred) if pred.exists() else None,
            "metrics_path": str(metrics_p) if metrics_p.exists() else None,
            "receipt_path": str(receipt_p) if receipt_p.exists() else None,
            "n_rows": val["n_rows"], "n_unique_ids": val["n_unique_ids"],
            "n_duplicate_ids": (val["n_rows"] - val["n_unique_ids"]) if val["n_rows"] is not None and val["n_unique_ids"] is not None else None,
            "n_missing_expected": val["n_missing_expected"], "n_empty": val["n_empty"],
            "throughput_samples_per_sec": round(t.get("n_eval_samples", 0) / (t.get("actual_gpu_hours", 0) * 3600), 6)
                if t.get("n_eval_samples") and t.get("actual_gpu_hours") else None,
            "certified_formal_result": bool(state == "COMPLETE_VERIFIED" and derived == "COMPLETE_VERIFIED"
                                             and (t.get("n_eval_samples") or 0) > 0 and val.get("metrics_present")),
            "prediction_sha256": val["sha256"],
            "prediction_bytes": pred.stat().st_size if pred.exists() else None,
            "prediction_mtime_utc": datetime.fromtimestamp(pred.stat().st_mtime, timezone.utc).isoformat() if pred.exists() else None,
            "metrics_present": val["metrics_present"],
            "receipt_present": val["receipt_present"],
            "metrics": metrics_all,
        }
        out.append(row)
        if t.get("actual_gpu_hours") or state == "COMPLETE_VERIFIED":
            ledger.append({
                "task_id": tid, "phase": t.get("phase"), "state": state,
                "started_utc": t.get("started_utc"), "finished_utc": t.get("finished_utc"),
                "actual_gpu_hours": t.get("actual_gpu_hours"),
            "wall_hours": (round((datetime.fromisoformat(t["finished_utc"]) - datetime.fromisoformat(t["started_utc"])).total_seconds()/3600, 4)
                           if t.get("finished_utc") and t.get("started_utc") else None),
                "n_eval_samples": t.get("n_eval_samples"),
                "measured_s_per_sample": round(t.get("actual_gpu_hours", 0) * 3600 / t.get("n_eval_samples"), 4) if t.get("n_eval_samples") else None,
            })
    return out, dag


def phase_progress(rows: list[dict]) -> dict:
    phases = defaultdict(lambda: {"total": 0, "states": Counter(), "completed_eval_groups": 0,
                                  "pending_eval_groups": 0, "gpu_hours": 0.0})
    for r in rows:
        p = phases[r["phase"]]
        p["total"] += 1
        p["states"][r["state"]] += 1
        p["gpu_hours"] += float(r.get("actual_gpu_hours") or 0.0)
        if r["state"] == "COMPLETE_VERIFIED" and (r.get("n_eval_samples") or 0) > 0:
            p["completed_eval_groups"] += 1
        if r["derived_state"] == "COMPLETED_PENDING_VERIFICATION":
            p["pending_eval_groups"] += 1
    return {p: {"purpose": phase_purpose(p), "total": v["total"],
                "states": dict(v["states"]),
                "completed_eval_groups": v["completed_eval_groups"],
                "pending_eval_groups": v["pending_eval_groups"],
                "gpu_hours": round(v["gpu_hours"], 4)} for p, v in sorted(phases.items())}


def results_table(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        m = (r.get("metrics") or {}).get(PRIMARY_SPLIT)
        if not m:
            continue
        out.append({
            "task_id": r["task_id"], "phase": r["phase"], "database": r["database"],
            "ranking": r["ranking"], "k": r["k"], "filter_method": r["filter_method"],
            "adaptive_policy": r["adaptive_policy"], "chain_id": r["chain_id"],
            "split": PRIMARY_SPLIT, "n_queries": m.get("n_queries"),
            "CIDEr_x100": m.get("CIDEr_x100"), "Bleu_1": m.get("Bleu_1"),
            "Bleu_2": m.get("Bleu_2"), "Bleu_3": m.get("Bleu_3"), "Bleu_4": m.get("Bleu_4"),
            "METEOR": m.get("METEOR"), "ROUGE_L": m.get("ROUGE_L"),
            "dev300_CIDEr_x100": ((r.get("metrics") or {}).get("dev300") or {}).get("CIDEr_x100"),
            "test2690_CIDEr_x100": ((r.get("metrics") or {}).get(SENSITIVITY_SPLIT) or {}).get("CIDEr_x100"),
            "prediction_path": r.get("prediction_path"),
            "prediction_sha256": r.get("prediction_sha256"),
            "metrics_path": r.get("metrics_path"),
            "gpu_hours": r.get("actual_gpu_hours"),
        })
    return sorted(out, key=lambda x: (x["phase"], x["database"] or "", x["ranking"] or "",
                                      x["filter_method"] or "", x["adaptive_policy"] or "",
                                      x["chain_id"] or "", x["k"] or 0))


def per_sample(task: str, split: str = PRIMARY_SPLIT) -> dict[str, float] | None:
    p = RT / "runs" / task / "METRICS_SPLITS.json"
    d = load(p, {}) or {}
    sp = (d.get("splits") or {}).get(split) or {}
    ps = sp.get("per_sample_cider")
    if not isinstance(ps, dict) or not ps:
        return None
    return {str(k): float(v) for k, v in ps.items()}


def run_stats(rows: list[dict]) -> dict:
    from uarcap_qfes.stats_analysis import (
        source_clustered_bootstrap_paired, paired_did_interaction, holm_bonferroni)
    completed = {r["task_id"] for r in rows if r["state"] == "COMPLETE_VERIFIED"}
    cache_key_src = []
    for r in rows:
        if r["state"] == "COMPLETE_VERIFIED" and r.get("metrics_path"):
            cache_key_src.append(f'{r["task_id"]}:{r.get("prediction_sha256")}:{r.get("metrics_path")}')
    cache_key = hashlib.sha256(("|".join(sorted(cache_key_src)) + f"|{PRIMARY_SPLIT}|{N_BOOT}|v2").encode()).hexdigest()
    cached = load(CACHE, {}) if CACHE.exists() else {}
    if cached.get("cache_key") == cache_key:
        return {**cached["stats"], "cache_hit": True}

    def paired(a, b, split=PRIMARY_SPLIT):
        pa, pb = per_sample(a, split), per_sample(b, split)
        if pa and pb:
            return source_clustered_bootstrap_paired(pa, pb, n_boot=N_BOOT, seed=42)
        return None

    def did(a, b, c, d, split=PRIMARY_SPLIT):
        ps = [per_sample(x, split) for x in (a, b, c, d)]
        if all(ps):
            return paired_did_interaction(*ps, n_boot=N_BOOT, seed=42)
        return None

    conf, expl = {}, {}

    def add_conf(key, a, b):
        r = paired(a, b)
        if r:
            conf[key] = {**r, "comparison": f"{a} - {b}", "design": "confirmatory_available_subset"}

    add_conf("CONF_1_FULL_VS_ORIG_K7", "p0__videoufo_full__original__k7", "p0__msrvtt_orig__original__k7")
    r2 = did("p0__videoufo_full__original__k7", "p0__videoufo_full__original__k5",
             "p0__msrvtt_orig__original__k7", "p0__msrvtt_orig__original__k5")
    if r2:
        conf["CONF_2_DB_X_K5_TO_K7"] = {**r2, "design": "confirmatory_available_subset"}
    for rank, tag in (("d", "D"), ("cf", "CF")):
        r3 = did("p0__videoufo_full__original__k7", "p0__videoufo_full__original__k1",
                 f"p1__videoufo_full__{rank}__k7", f"p1__videoufo_full__{rank}__k1")
        if r3:
            conf[f"CONF_3_RANK_ORIG_VS_{tag}_K1_TO_K7"] = {**r3, "design": "confirmatory_available_subset"}

    # exploratory: corpus scaling vs MSR-VTT at each k (Holm within k family)
    for k in KS:
        fam = {}
        base = f"p0__msrvtt_orig__original__k{k}"
        for db in SCALES:
            r = paired(f"p0__{db}__original__k{k}", base)
            if r:
                fam[f"RQ1_{db}_VS_MSRVTT_K{k}"] = {**r, "comparison": f"p0__{db}__original__k{k} - {base}"}
        if fam:
            hb = holm_bonferroni({k2: v["p_two_sided"] for k2, v in fam.items()})
            for k2 in fam:
                fam[k2].update(hb.get(k2, {}))
            expl[f"RQ1_K{k}_SCALE_VS_MSRVTT"] = fam

    # exploratory: P1 ranking variants vs original, per db and k
    for db in ("msrvtt_orig", "videoufo_full"):
        for k in KS:
            fam = {}
            for rank, tag in (("d", "D"), ("cf", "CF")):
                r = paired(f"p1__{db}__{rank}__k{k}", f"p0__{db}__original__k{k}")
                if r:
                    fam[f"P1_{tag}_VS_ORIG_{db}_K{k}"] = {**r, "comparison": f"p1__{db}__{rank}__k{k} - p0__{db}__original__k{k}"}
            if fam:
                hb = holm_bonferroni({k2: v["p_two_sided"] for k2, v in fam.items()})
                for k2 in fam:
                    fam[k2].update(hb.get(k2, {}))
                expl[f"P1_RANKING_{db}_K{k}"] = fam

    # exploratory: P5 policies vs original k7, per database
    for db in ("msrvtt_orig", "videoufo_100k", "videoufo_full"):
        fam = {}
        for pol in ("a1_query_relevance_adaptive", "a2_marginal_info_gain_adaptive",
                    "hist_simgap_fair", "fixed_mean_token_matched_ctrl"):
            r = paired(f"p5__{db}__{pol}", f"p0__{db}__original__k7")
            if r:
                fam[f"P5_{pol}_VS_ORIG_K7_{db}"] = {**r, "comparison": f"p5__{db}__{pol} - p0__{db}__original__k7"}
        if fam:
            hb = holm_bonferroni({k2: v["p_two_sided"] for k2, v in fam.items()})
            for k2 in fam:
                fam[k2].update(hb.get(k2, {}))
            expl[f"P5_POLICY_VS_ORIG_{db}_K7"] = fam

    # sensitivity on untouched test2690 for the same confirmatory and RQ1 contrasts
    sens = {}
    for key, (a, b) in {
        "CONF_1_FULL_VS_ORIG_K7": ("p0__videoufo_full__original__k7", "p0__msrvtt_orig__original__k7"),
    }.items():
        r = paired(a, b, SENSITIVITY_SPLIT)
        if r:
            sens[key] = r
    for k in KS:
        fam = {}
        base = f"p0__msrvtt_orig__original__k{k}"
        for db in SCALES:
            r = paired(f"p0__{db}__original__k{k}", base, SENSITIVITY_SPLIT)
            if r:
                fam[f"RQ1_{db}_VS_MSRVTT_K{k}"] = r
        if fam:
            hb = holm_bonferroni({k2: v["p_two_sided"] for k2, v in fam.items()})
            for k2 in fam:
                fam[k2].update(hb.get(k2, {}))
            sens[f"RQ1_K{k}"] = fam

    if conf:
        hb = holm_bonferroni({k2: v["p_two_sided"] for k2, v in conf.items()})
        for k2 in conf:
            conf[k2].update(hb.get(k2, {}))
    stats = {
        "schema": "uarcap_v3.live_statistics.v1",
        "protocol_version": "3.0.0-frozen-20261206",
        "generated_utc": UTC(),
        "primary_split": PRIMARY_SPLIT,
        "sensitivity_split": SENSITIVITY_SPLIT,
        "n_boot": N_BOOT, "seed": 42,
        "confirmatory_available_subset": conf,
        "exploratory": expl,
        "sensitivity_test2690": sens,
        "confirmatory_family_note": "Only CONF_1..CONF_3 are testable now. CONF_4..CONF_8 require P2/QFES runs that are blocked by the P2 gate failure. Holm adjustment below is within the 4 available tests, not the full pre-registered 8-test family; treat as interim, not family-complete confirmatory inference.",
        "non_factuality_disclaimer": "CIDEr/BLEU/METEOR/ROUGE-L are lexical metrics, not factual correctness.",
    }
    write_json("statistics_cache.json", {"cache_key": cache_key, "stats": stats})
    return {**stats, "cache_hit": False}


def current_running(tasks: list[dict]) -> dict:
    hb = load(RT / "HEARTBEAT.json", {}) or {}
    run = next((t for t in tasks if t.get("state") == "RUNNING"), None)
    now = time.time()
    age = now - float(hb.get("epoch") or 0) if hb.get("epoch") else None
    rate = None
    eta_h = None
    if run and hb.get("task_id") == run["task_id"] and hb.get("samples_done"):
        try:
            start = datetime.fromisoformat(run["started_utc"]).timestamp()
            elapsed = max(1.0, now - start)
            rate = float(hb["samples_done"]) / elapsed
            rem = float(hb.get("total_samples") or run.get("n_eval_samples") or 0) - float(hb["samples_done"])
            eta_h = rem / rate / 3600 if rate > 0 else None
        except Exception:
            pass
    try:
        pid = int((RT / "worker.pid").read_text().strip())
        alive = Path(f"/proc/{pid}").exists()
    except Exception:
        pid, alive = None, False
    return {
        "generated_utc": UTC(),
        "worker_pid": pid,
        "worker_alive": alive,
        "task_status": ("RUNNING" if alive else "ORPHAN_RUNNING") if run else None,
        "recovery_status": None if alive else ("ORPHAN_RUNNING_AWAITING_RECOVERY" if run else "NO_RUNNING_TASK"),
        "gpu_idle_since_utc": (hb.get("utc") if (not alive) else None),
        "heartbeat": hb, "heartbeat_age_sec": round(age, 1) if age is not None else None,
        "running_task": run["task_id"] if run else None,
        "running_config": run.get("config") if run else None,
        "samples_done": hb.get("samples_done"), "total_samples": hb.get("total_samples"),
        "observed_samples_per_sec": round(rate, 5) if rate else None,
        "observed_s_per_sample": round(1 / rate, 4) if rate else None,
        "task_eta_hours_at_current_rate": round(eta_h, 3) if eta_h else None,
    }


def _eta_notes(running: dict, n_blocked: int) -> list[str]:
    notes = [
        "ETA covers only currently runnable tasks (READY/PENDING/RUNNING); blocked tasks are reported separately.",
        "GPU is assumed dedicated and serial, as observed.",
    ]
    gp = RT / "preflight/QFES_DEV300_GATE_REPORT.json"
    g = load(gp, {}) if gp.exists() else {}
    if g.get("p2_formal_authorized"):
        notes.append(
            "P2 tokenizer gate PASSED (real dev300 four-tier gate); QFES formal runs are authorized "
            f"(gain vs original k7 = {g.get('dev300_gain_vs_original_k7')}, "
            f"vs random mean = {g.get('dev300_gain_vs_random_mean')})."
        )
    elif g:
        notes.append("P2 gate report exists but p2_formal_authorized is false; see P2_GATE_RESULT.json.")
    else:
        notes.append("P2 gate report not found; QFES formal tasks remain gated by the frozen protocol.")
    notes.append(
        f"Blocked tasks now: {n_blocked}. P9 VidHalluc remains independently asset-blocked "
        "(missing ACH-MCQ/GT/manifest and X-CLIP query bank); the tokenizer fix does not supply them."
    )
    if not running.get("worker_alive"):
        notes.append("WARNING: worker is not alive; ETA is conditional on recovery. See WORKER_RECOVERY_RECEIPT.json.")
    return notes


def eta_estimate(rows: list[dict], dag: dict, running: dict) -> dict:
    remaining = [r for r in rows if r["state"] in ("READY", "PENDING")]
    blocked = [r for r in rows if str(r["state"]).startswith("BLOCKED")]
    rem_h = sum(float(r.get("est_gpu_hours") or 0) for r in remaining)
    blocked_h = sum(float(r.get("est_gpu_hours") or 0) for r in blocked)
    rem_samples = sum(int(r.get("n_eval_samples") or 0) for r in remaining)
    # measured throughput from completed eval tasks
    rates = []
    for r in rows:
        if r["state"] == "COMPLETE_VERIFIED" and r.get("n_eval_samples") and r.get("actual_gpu_hours"):
            rates.append(float(r["actual_gpu_hours"]) * 3600 / float(r["n_eval_samples"]))
    rates.sort()
    med = rates[len(rates) // 2] if rates else None
    mean = sum(rates) / len(rates) if rates else None
    measured_h = (rem_samples * med / 3600) if med else None
    now = datetime.now(timezone.utc)
    def ts(h):
        return (now.timestamp() + h * 3600) if h else None
    def iso(t):
        return datetime.fromtimestamp(t, timezone.utc).isoformat() if t else None
    base_h = max(rem_h, measured_h or 0)
    return {
        "generated_utc": UTC(),
        "completed_groups_total": sum(1 for r in rows if r["state"] == "COMPLETE_VERIFIED"),
        "completed_eval_groups": sum(1 for r in rows if r["state"] == "COMPLETE_VERIFIED" and (r.get("n_eval_samples") or 0) > 0),
        "running_groups": sum(1 for r in rows if r["state"] == "RUNNING"),
        "runnable_remaining_groups": len(remaining),
        "runnable_remaining_eval_samples": rem_samples,
        "runnable_remaining_est_gpu_hours": round(rem_h, 3),
        "blocked_groups": len(blocked),
        "blocked_est_gpu_hours_if_unblocked": round(blocked_h, 3),
        "measured_median_s_per_sample": round(med, 4) if med else None,
        "measured_mean_s_per_sample": round(mean, 4) if mean else None,
        "measured_remaining_hours": round(measured_h, 3) if measured_h else None,
        "current_task_eta_hours": running.get("task_eta_hours_at_current_rate"),
        "scenarios": {
            "optimistic_measured_throughput": {"hours": round(measured_h, 3) if measured_h else None, "eta_utc": iso(ts(measured_h)) if measured_h else None},
            "baseline_dag_estimate": {"hours": round(rem_h, 3), "eta_utc": iso(ts(rem_h))},
            "conservative_estimate_plus_25pct": {"hours": round(base_h * 1.25, 3), "eta_utc": iso(ts(base_h * 1.25))},
        },
        "notes": _eta_notes(running, len(blocked)),
    }


def blockers(rows: list[dict]) -> dict:
    failed = [{k: r.get(k) for k in ("task_id", "phase", "failure_reason", "attempts_events",
                                     "actual_cpu_hours", "actual_gpu_hours", "last_event_utc")}
              for r in rows if r["state"] == "FAILED"]
    blocked = Counter(r.get("blocked_reason") for r in rows if str(r["state"]).startswith("BLOCKED"))
    return {"failed_tasks": failed,
            "blocked_counts_by_reason": dict(blocked),
            "blocked_tasks": [{k: r.get(k) for k in ("task_id", "phase", "blocked_reason", "depends_on")}
                              for r in rows if str(r["state"]).startswith("BLOCKED")]}


def other_projects() -> dict:
    out = {}
    dd = Path("/home/bn/uarcap_direction_d_ext_results_wt/research/uarcap_direction_d_extension/results/extension_partial_20261205/FINAL_20261205/FINAL_COMPLETION_RECEIPT.json")
    out["direction_d_extension"] = load(dd, {"status": "UNKNOWN"})
    pkg_manifest = Path("/home/bn/uarcap_pkg2_runtime/delivery/UARCAP_PKG2_RESULTS_20261204T012750Z_MANIFEST.json")
    out["package_2"] = {"manifest": str(pkg_manifest), "exists": pkg_manifest.exists(),
                        "manifest_data": load(pkg_manifest, {})}
    op = Path("/home/bn/uarcap_original_baseline_results_wt/research/original_paper_faithful_baseline/results/RESULTS_TABLE.json")
    out["original_paper_faithful"] = {"results_table": load(op, {}),
                                      "note": "Five-scale k=7 complete; k=1/3/5 matrix for six scales not started (legacy k7 queue completed)."}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, dag = collect_task_status()
    write_json("TASK_STATUS_FULL.json", {"generated_utc": UTC(), "n_tasks": len(rows),
                                          "dag_status": dag.get("dag_status"),
                                          "dag_updated_utc": dag.get("updated_utc"),
                                          "tasks": rows})
    fields = ["task_id", "phase", "task_type", "task_purpose", "state", "derived_state", "milestone_stage",
              "priority_tier", "is_extended_pool", "database", "ranking", "k", "filter_method",
              "adaptive_policy", "chain_id", "n_eval_samples", "n_rows", "n_unique_ids",
              "n_missing_expected", "n_empty", "n_duplicate_ids", "throughput_samples_per_sec",
              "certified_formal_result", "started_utc", "finished_utc", "last_event_utc",
              "prediction_mtime_utc",
              "attempts_dag", "attempts_events", "actual_gpu_hours", "wall_hours", "est_gpu_hours",
              "failure_reason", "blocked_reason", "prediction_sha256", "prediction_path"]
    write_csv("TASK_STATUS_FULL.csv", rows, fields)
    write_json("PHASE_PROGRESS.json", {"generated_utc": UTC(), "phases": phase_progress(rows)})
    res = results_table(rows)
    write_json("ALL_EXPERIMENT_RESULTS.json", {"generated_utc": UTC(), "split": PRIMARY_SPLIT,
                                               "n_results": len(res), "results": res})
    write_csv("ALL_EXPERIMENT_RESULTS.csv", res,
              ["task_id", "phase", "database", "ranking", "k", "filter_method", "adaptive_policy",
               "chain_id", "split", "n_queries", "CIDEr_x100", "Bleu_1", "Bleu_2", "Bleu_3",
               "Bleu_4", "METEOR", "ROUGE_L", "dev300_CIDEr_x100", "test2690_CIDEr_x100",
               "prediction_path", "prediction_sha256"])
    stats = run_stats(rows)
    write_json("STATISTICAL_RESULTS.json", stats)
    stat_rows = []
    for fam, tests in (stats.get("exploratory") or {}).items():
        for name, v in tests.items():
            stat_rows.append({"family": fam, "test": name, "mean_diff": v.get("mean_diff"),
                              "ci95_low": v.get("ci95_low"), "ci95_high": v.get("ci95_high"),
                              "p_two_sided": v.get("p_two_sided"), "p_holm": v.get("adjusted_p_holm"),
                              "reject": v.get("reject_at_alpha"), "n": v.get("n_queries"),
                              "split": PRIMARY_SPLIT})
    for name, v in (stats.get("confirmatory_available_subset") or {}).items():
        stat_rows.append({"family": "CONFIRMATORY_AVAILABLE_SUBSET", "test": name,
                          "mean_diff": v.get("mean_diff"), "ci95_low": v.get("ci95_low"),
                          "ci95_high": v.get("ci95_high"), "p_two_sided": v.get("p_two_sided"),
                          "p_holm": v.get("adjusted_p_holm"), "reject": v.get("reject_at_alpha"),
                          "n": v.get("n_queries"), "split": PRIMARY_SPLIT})
    write_csv("STATISTICAL_RESULTS.csv", stat_rows,
              ["family", "test", "mean_diff", "ci95_low", "ci95_high", "p_two_sided", "p_holm",
               "reject", "n", "split"])
    pending = [r for r in rows if r["state"] == "COMPLETE_VERIFIED" and (r.get("n_eval_samples") or 0) > 0
               and r["derived_state"] != "COMPLETE_VERIFIED"]
    write_json("METRICS_PENDING.json", {"generated_utc": UTC(), "pending": pending,
                                        "n_pending": len(pending),
                                        "note": "Completed predictions without verified metrics/receipt; none should be treated as formal results."})
    running = current_running(dag.get("tasks", []))
    write_json("CURRENT_RUNNING_TASK.json", running)
    ledger = {"generated_utc": UTC(),
              "actual_completed_gpu_hours": round(sum(float(r.get("actual_gpu_hours") or 0) for r in rows), 4),
              "n_tasks_with_gpu_hours": sum(1 for r in rows if r.get("actual_gpu_hours")),
              "by_phase": {p: round(sum(float(r.get("actual_gpu_hours") or 0) for r in rows if r["phase"] == p), 4)
                           for p in sorted({r["phase"] for r in rows})},
              "tasks": [{k: r.get(k) for k in ("task_id", "phase", "state", "started_utc", "finished_utc",
                                               "actual_gpu_hours", "n_eval_samples", "n_rows")}
                        for r in rows if r.get("actual_gpu_hours")]}
    write_json("GPU_RUNTIME_LEDGER.json", ledger)
    write_json("ETA_ESTIMATE.json", eta_estimate(rows, dag, running))
    bl = blockers(rows)
    bl["generated_utc"] = UTC()
    bl["other_projects"] = other_projects()
    write_json("FAILURE_AND_BLOCKER_REPORT.json", bl)
    ev = []
    for r in rows:
        if r.get("prediction_path"):
            ev.append({"task_id": r["task_id"], "phase": r["phase"], "database": r["database"],
                       "ranking": r["ranking"], "k": r["k"], "path": r["prediction_path"],
                       "bytes": r.get("prediction_bytes"), "sha256": r.get("prediction_sha256"),
                       "rows": r.get("n_rows"), "metrics_path": r.get("metrics_path"),
                       "receipt_path": r.get("receipt_path")})
    write_json("EVIDENCE_INDEX.json", {"generated_utc": UTC(), "n_entries": len(ev), "entries": ev})
    write_json("COLLECTOR_STATUS.json", {"generated_utc": UTC(), "runtime_root": str(RT),
                                         "repo_root": str(REPO), "n_tasks": len(rows),
                                         "n_results": len(res), "stats_cache_hit": stats.get("cache_hit"),
                                         "n_boot": N_BOOT, "gpu_used": False})
    print(f"OK tasks={len(rows)} results={len(res)} stats_cache_hit={stats.get('cache_hit')}")


if __name__ == "__main__":
    main()
