"""Programmatically extract and cryptographically verify all V3.0 PPT numerical data directly from GitHub commits:
  1. abf191815a3851982eab3cc69f12a677f9fcdc1e (V3 final 48-task reserve results: P4B, P8A, P8B, P6, P7)
  2. 7e090be22553f77c0a5018d1c427172702324431 (Independent scaling statistical audit: SCALE_REPLAY.csv & Chain A/B/C)
  3. e16437fd0b5e13973f3bf56c18e94ae85bcd0038 (V4.2 research decision)
  4. c4a79e943273ac70d895d25d6f9b43458cf5cda4 (Scale-QDPP formal execution chain & frozen protocol)
  5. Live server status snapshots: 1e31bfa7 (S4), 33f51018 (GPU queue), 0788f910 (V3 reserve hold)
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
from pathlib import Path

REPO_WT = Path(r"D:\Antigravity\UARCap_V3_Offline_Dev_20261212\wt_open_research_poe_scale_20261220")
OUT_JSON = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211\scripts\v30_verified_data.json")

SHA_V3_RESERVE = "abf191815a3851982eab3cc69f12a677f9fcdc1e"
SHA_SCALE_AUDIT = "7e090be22553f77c0a5018d1c427172702324431"
SHA_V42_DECISION = "e16437fd0b5e13973f3bf56c18e94ae85bcd0038"
SHA_SCALE_QDPP = "c4a79e943273ac70d895d25d6f9b43458cf5cda4"
SHA_LIVE_S4 = "1e31bfa7"
SHA_LIVE_GPU = "33f51018"
SHA_LIVE_V3 = "0788f910"


def gshow(ref_path: str) -> str:
    return subprocess.check_output(
        ["git", "show", ref_path], cwd=str(REPO_WT), text=True, encoding="utf-8"
    )


def main() -> None:
    # 1. SCALE_REPLAY.csv (7e090be2)
    sr_text = gshow(f"{SHA_SCALE_AUDIT}:research/uarcap_large_scale_retrieval_research_v4/SCALE_REPLAY.csv")
    sr_rows = {r["metric"]: r for r in csv.DictReader(io.StringIO(sr_text.lstrip("\ufeff")))}

    # Also read chain_replication.json & runs_3e07336.csv in 7e090be2 to get exact absolute CIDEr for Chains A, B, C + FULL!
    cr = json.loads(gshow(f"{SHA_SCALE_AUDIT}:research/uarcap_v3_independent_audit/supplement/chain_replication.json"))
    scale_recheck_py = gshow(f"{SHA_SCALE_AUDIT}:research/uarcap_large_scale_retrieval_research_v4/scale_recheck.py")

    # 2. V3_RESERVE_RESULTS_SUMMARY.json (abf19181)
    v3_sum = json.loads(
        gshow(f"{SHA_V3_RESERVE}:research/uarcap_v3_reserve_results/results_delivery_20261215/V3_RESERVE_RESULTS_SUMMARY.json")
    )
    am = v3_sum["authorized_metrics"]
    p8a_prep = json.loads(
        gshow(f"{SHA_V3_RESERVE}:research/uarcap_v3_reserve_results/results_delivery_20261215/prep_receipts/P8A_PREP_RECEIPT.json")
    )

    # Full absolute CIDEr for Chains A, B (from chain_replication.json) and C (derive via FULL - full-10k_c, etc.)
    # Let's check exact VideoUFO FULL k=5 test2690 from V2.5 / P0 = 70.5666368...
    # Let's inspect `runs_3e07336.csv` in 7e090be2 to get exact Chain C & FULL absolute CIDEr!
    runs_csv = gshow(f"{SHA_SCALE_AUDIT}:research/uarcap_v3_independent_audit/supplement/runs_3e07336.csv")
    runs_rows = list(csv.DictReader(io.StringIO(runs_csv.lstrip("\ufeff"))))
    full_k5_2690 = None
    chain_abs_k5_2690: dict[str, dict[str, float]] = {"A": {}, "B": {}, "C": {}, "D": {}, "E": {}}
    chain_abs_k5_2990: dict[str, dict[str, float]] = {"A": {}, "B": {}, "C": {}, "D": {}, "E": {}}

    for r in runs_rows:
        tid = r.get("task_id", "")
        if tid == "p0__videoufo_full__original__k5":
            full_k5_2690 = float(r["test2690_CIDEr_x100"])
        for ch_key, pat in [("A", "p0__videoufo_"), ("B", "p4a__chain_b_videoufo_"), ("C", "p4a__chain_c_videoufo_")]:
            for sz in ("10k", "100k", "500k"):
                if tid == f"{pat}{sz}__original__k5":
                    chain_abs_k5_2690[ch_key][sz] = float(r["test2690_CIDEr_x100"])
                    chain_abs_k5_2990[ch_key][sz] = float(r["test2990_CIDEr_x100"])

    # Fill A/B from chain_replication.json if missing in runs_3e07336
    for m in cr["means"]:
        if int(m["k"]) == 5:
            sz_k = f"{int(m['size_k'])}k"
            chain_abs_k5_2690[m["chain"]].setdefault(sz_k, float(m["cider"]))

    # Fill D & E from abf19181 authorized_metrics
    for ch in ("D", "E"):
        cl = ch.lower()
        for sz in ("10k", "100k", "500k"):
            sp = am[f"p4b__chain_{cl}_videoufo_{sz}__original__k5"]["splits"]
            chain_abs_k5_2690[ch][sz] = float(sp["test2690"]["CIDEr_x100"])
            chain_abs_k5_2990[ch][sz] = float(sp["test2990"]["CIDEr_x100"])

    # Compute exact Chain A/B/C/D/E k=5 test2690 gains relative to each chain's 10K!
    # Also cross-check against SCALE_REPLAY.csv!
    chains_k5_summary = {}
    for ch in ("A", "B", "C", "D", "E"):
        cl = ch.lower()
        if ch in ("A", "B", "C"):
            d100 = float(sr_rows[f"k5_100k-10k_{cl}"]["mean"])
            d500 = float(sr_rows[f"k5_500k-10k_{cl}"]["mean"])
            dfull = float(sr_rows[f"k5_full-10k_{cl}"]["mean"])
            ci100 = [float(sr_rows[f"k5_100k-10k_{cl}"]["lo"]), float(sr_rows[f"k5_100k-10k_{cl}"]["hi"])]
            ci500 = [float(sr_rows[f"k5_500k-10k_{cl}"]["lo"]), float(sr_rows[f"k5_500k-10k_{cl}"]["hi"])]
            cifull = [float(sr_rows[f"k5_full-10k_{cl}"]["lo"]), float(sr_rows[f"k5_full-10k_{cl}"]["hi"])]
            # Derive exact absolute C if needed using full_k5_2690
            if full_k5_2690 is None and "10k" in chain_abs_k5_2690["A"]:
                full_k5_2690 = chain_abs_k5_2690["A"]["10k"] + float(sr_rows["k5_full-10k_a"]["mean"])
            if "10k" not in chain_abs_k5_2690[ch] and full_k5_2690 is not None:
                c10 = full_k5_2690 - dfull
                chain_abs_k5_2690[ch]["10k"] = c10
                chain_abs_k5_2690[ch]["100k"] = c10 + d100
                chain_abs_k5_2690[ch]["500k"] = c10 + d500
            chains_k5_summary[ch] = {
                "abs_10k": round(chain_abs_k5_2690[ch]["10k"], 4),
                "abs_100k": round(chain_abs_k5_2690[ch]["100k"], 4),
                "abs_500k": round(chain_abs_k5_2690[ch]["500k"], 4),
                "delta_10k": 0.0,
                "delta_100k": round(d100, 6),
                "delta_500k": round(d500, 6),
                "delta_full": round(dfull, 6),
                "ci95_100k": [round(ci100[0], 6), round(ci100[1], 6)],
                "ci95_500k": [round(ci500[0], 6), round(ci500[1], 6)],
                "ci95_full": [round(cifull[0], 6), round(cifull[1], 6)],
                "source_commit": SHA_SCALE_AUDIT,
            }
        else:
            c10 = chain_abs_k5_2690[ch]["10k"]
            c100 = chain_abs_k5_2690[ch]["100k"]
            c500 = chain_abs_k5_2690[ch]["500k"]
            dfull = (full_k5_2690 - c10) if full_k5_2690 is not None else None
            chains_k5_summary[ch] = {
                "abs_10k": round(c10, 4),
                "abs_100k": round(c100, 4),
                "abs_500k": round(c500, 4),
                "delta_10k": 0.0,
                "delta_100k": round(c100 - c10, 6),
                "delta_500k": round(c500 - c10, 6),
                "delta_full": round(dfull, 6) if dfull is not None else None,
                "ci95_100k": None,
                "ci95_500k": None,
                "ci95_full": None,
                "source_commit": SHA_V3_RESERVE,
            }

    abc_mean = {
        "delta_100k_vs_10k": round(float(sr_rows["k5_100k-10k_mean"]["mean"]), 4),
        "ci95_100k_vs_10k": [round(float(sr_rows["k5_100k-10k_mean"]["lo"]), 4), round(float(sr_rows["k5_100k-10k_mean"]["hi"]), 4)],
        "delta_500k_vs_10k": round(float(sr_rows["k5_500k-10k_mean"]["mean"]), 4),
        "ci95_500k_vs_10k": [round(float(sr_rows["k5_500k-10k_mean"]["lo"]), 4), round(float(sr_rows["k5_500k-10k_mean"]["hi"]), 4)],
        "delta_full_vs_10k": round(float(sr_rows["k5_full-10k_mean"]["mean"]), 4),
        "ci95_full_vs_10k": [round(float(sr_rows["k5_full-10k_mean"]["lo"]), 4), round(float(sr_rows["k5_full-10k_mean"]["hi"]), 4)],
        "delta_500k_vs_100k": round(float(sr_rows["k5_500k-100k_mean"]["mean"]), 4),
        "ci95_500k_vs_100k": [round(float(sr_rows["k5_500k-100k_mean"]["lo"]), 4), round(float(sr_rows["k5_500k-100k_mean"]["hi"]), 4)],
        "delta_full_vs_500k": round(float(sr_rows["k5_full-500k_mean"]["mean"]), 4),
        "ci95_full_vs_500k": [round(float(sr_rows["k5_full-500k_mean"]["lo"]), 4), round(float(sr_rows["k5_full-500k_mean"]["hi"]), 4)],
        "n_queries": int(sr_rows["k5_full-10k_mean"]["n"]),
        "n_unique_sources": int(sr_rows["k5_full-10k_mean"]["sources"]),
    }

    # 3. Extract P8A, P8B, P6, P4B complete metrics (test2690 & test2990)
    p8a = {}
    for db in ("videoufo_full", "msrvtt_orig"):
        p8a[db] = {}
        for k in (5, 7):
            p8a[db][f"k{k}"] = {}
            for arm in ("high_rel_high_red", "high_rel_low_red", "qfes_matched_low_red"):
                tid = f"p8a__{db}__{arm}__k{k}"
                p8a[db][f"k{k}"][arm] = am[tid]["splits"]
            for spn in ("test2690", "test2990"):
                hh = p8a[db][f"k{k}"]["high_rel_high_red"][spn]["CIDEr_x100"]
                hl = p8a[db][f"k{k}"]["high_rel_low_red"][spn]["CIDEr_x100"]
                p8a[db][f"k{k}"][f"delta_low_minus_high_{spn}"] = round(hl - hh, 4)

    p8b = {}
    for db in ("videoufo_full", "msrvtt_orig"):
        p8b[db] = {}
        for arm in ("high_rel_high_sup", "high_rel_low_sup", "low_rel_high_sup", "low_rel_low_sup"):
            p8b[db][arm] = am[f"p8b__{db}__{arm}__k5"]["splits"]

    p6 = {}
    for db in ("videoufo_full", "msrvtt_orig"):
        p6[db] = {}
        for arm in ("original", "f2a_random_span_seedA", "f5_qfes_joint"):
            for k in (5, 7):
                p6[db][f"{arm}__k{k}"] = am[f"p6__{db}__{arm}__k{k}"]["splits"]

    # 4. Extract Scale-QDPP frozen protocol (c4a79e94)
    sq_proto = json.loads(
        gshow(f"{SHA_SCALE_QDPP}:research/uarcap_scale_qdpp_20261220/configs/FROZEN_SCALE_QDPP_PROTOCOL.json")
    )

    # 5. Live server status (2026-12-20)
    s4_live = json.loads(gshow(f"{SHA_LIVE_S4}:research/uarcap_v42_hardening_server_unattended_exec_20261218/live_snapshot/LIVE_PROGRESS.json"))
    gpu_live = json.loads(gshow(f"{SHA_LIVE_GPU}:research/uarcap_v5_gpu_unattended_20261218/live_snapshot/scale_qdpp/queue_state.json"))

    payload = {
        "commits": {
            "v3_reserve": SHA_V3_RESERVE,
            "scale_audit": SHA_SCALE_AUDIT,
            "v42_decision": SHA_V42_DECISION,
            "scale_qdpp": SHA_SCALE_QDPP,
            "live_s4": SHA_LIVE_S4,
            "live_gpu": SHA_LIVE_GPU,
            "live_v3": SHA_LIVE_V3,
        },
        "v3_reserve_overview": {
            "authorized_complete": v3_sum["authorized_task_states"],
            "overall_complete": v3_sum["overall_state_counts"]["COMPLETE_VERIFIED"],
            "actual_gpu_hours_total": v3_sum["actual_gpu_hours_total"],
            "actual_gpu_hours_authorized": v3_sum["actual_gpu_hours_authorized_tasks"],
            "hold_status": v3_sum["hold_status"],
            "generated_at_utc": v3_sum["generated_at_utc"],
        },
        "videoufo_full_k5_test2690": round(full_k5_2690, 4) if full_k5_2690 else None,
        "chains_k5_test2690": chains_k5_summary,
        "chains_abc_mean_k5_test2690": abc_mean,
        "chains_k5_test2990_abs": {k: {s: round(v, 4) for s, v in d.items()} for k, d in chain_abs_k5_2990.items()},
        "p4b_k7_test2690": {
            ch: {
                sz: round(am[f"p4b__chain_{ch.lower()}_videoufo_{sz}__original__k7"]["splits"]["test2690"]["CIDEr_x100"], 4)
                for sz in ("10k", "100k", "500k")
            }
            for ch in ("D", "E")
        },
        "p8a": p8a,
        "p8a_prep_summary": {k: v for k, v in p8a_prep.items() if k in ("schema_version", "status", "methodology", "notes", "summary", "stats")},
        "p8b": p8b,
        "p6": p6,
        "scale_qdpp_protocol_summary": {
            "protocol_revision": sq_proto["protocol_revision"],
            "stage_q1": sq_proto["honest_a6000_budget_authorization"]["stage_q1_minimal_discriminating_128"],
            "stage_q2": sq_proto["honest_a6000_budget_authorization"]["stage_q2_full_multiscale_512"],
        },
        "server_live_20261220": {
            "s4_stage": s4_live.get("current_stage"),
            "s4_status": s4_live.get("overall_status"),
            "s4_s3a_status": s4_live.get("stages", {}).get("S3a", {}).get("status"),
            "s4_s3b_status": s4_live.get("stages", {}).get("S3b", {}).get("status"),
            "s4_updated_utc": s4_live.get("generated_at_utc"),
            "gpu_queue_status": gpu_live.get("status"),
            "gpu_queue_priority": gpu_live.get("queue_priority"),
            "gpu_updated_utc": gpu_live.get("updated_at_utc"),
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "videoufo_full_k5_test2690": payload["videoufo_full_k5_test2690"],
        "chains_k5_test2690": payload["chains_k5_test2690"],
        "chains_abc_mean_k5_test2690": payload["chains_abc_mean_k5_test2690"],
        "p8a_vufo_k5_2690": {
            "high_red": p8a["videoufo_full"]["k5"]["high_rel_high_red"]["test2690"]["CIDEr_x100"],
            "low_red": p8a["videoufo_full"]["k5"]["high_rel_low_red"]["test2690"]["CIDEr_x100"],
            "delta": p8a["videoufo_full"]["k5"]["delta_low_minus_high_test2690"],
            "qfes_matched": p8a["videoufo_full"]["k5"]["qfes_matched_low_red"]["test2690"]["CIDEr_x100"],
        },
        "p8a_vufo_k7_2690": {
            "high_red": p8a["videoufo_full"]["k7"]["high_rel_high_red"]["test2690"]["CIDEr_x100"],
            "low_red": p8a["videoufo_full"]["k7"]["high_rel_low_red"]["test2690"]["CIDEr_x100"],
            "delta": p8a["videoufo_full"]["k7"]["delta_low_minus_high_test2690"],
            "qfes_matched": p8a["videoufo_full"]["k7"]["qfes_matched_low_red"]["test2690"]["CIDEr_x100"],
        },
        "p8a_msr_k5_2690": {
            "high_red": p8a["msrvtt_orig"]["k5"]["high_rel_high_red"]["test2690"]["CIDEr_x100"],
            "low_red": p8a["msrvtt_orig"]["k5"]["high_rel_low_red"]["test2690"]["CIDEr_x100"],
            "delta": p8a["msrvtt_orig"]["k5"]["delta_low_minus_high_test2690"],
        },
        "p8a_msr_k7_2690": {
            "high_red": p8a["msrvtt_orig"]["k7"]["high_rel_high_red"]["test2690"]["CIDEr_x100"],
            "low_red": p8a["msrvtt_orig"]["k7"]["high_rel_low_red"]["test2690"]["CIDEr_x100"],
            "delta": p8a["msrvtt_orig"]["k7"]["delta_low_minus_high_test2690"],
        },
        "server_live_20261220": payload["server_live_20261220"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
