import json
from pathlib import Path

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
LIVE = BASE / "source_repo" / "research" / "uarcap_v3_live_status"
RCA = LIVE / "retrieval_case_analysis"
OUT = BASE / "scripts" / "deep_details_report.txt"

lines = []
def log(s=""):
    lines.append(str(s))

# 1. Cross-database & within-database correlations
dist = json.loads((RCA / "RETRIEVAL_DISTRIBUTION_STATS.json").read_text(encoding="utf-8"))
log("=== 1. CROSS-DATABASE CORRELATIONS (k5 & k7) ===")
for kkey in ("k5", "k7"):
    log(f"\n--- {kkey} feature_difference_vs_delta_cider ---")
    for feat, vals in dist["cross_database"][kkey]["feature_difference_vs_delta_cider"].items():
        sp = vals.get("spearman", {})
        pe = vals.get("pearson", {})
        log(f"  {feat:30s} | spearman rho={sp.get('r', sp.get('rho', sp.get('stat')))} p={sp.get('p')} | pearson r={pe.get('r', pe.get('stat'))} p={pe.get('p')} | raw={sp}")
    log(f"\n--- {kkey} generated_difference_vs_delta_cider ---")
    for feat, vals in dist["cross_database"][kkey]["generated_difference_vs_delta_cider"].items():
        sp = vals.get("spearman", {})
        pe = vals.get("pearson", {})
        log(f"  {feat:30s} | spearman={sp} | pearson={pe}")

log("\n=== 2. WITHIN-DATABASE CORRELATIONS (k5) ===")
for db in ("msrvtt", "videoufo"):
    log(f"\n--- {db} k5 ---")
    for feat, vals in dist["extra_secondary_stats"]["within_database_feature_vs_sample_cider"][db]["k5"].items():
        log(f"  {feat:30s} | spearman={vals.get('spearman')} | pearson={vals.get('pearson')}")

# 2. Check public_artifacts contents
pub = LIVE / "public_artifacts"
log(f"\n=== 3. public_artifacts LISTING ({len(list(pub.rglob('*')))} items) ===")
pub_files = sorted(p.relative_to(pub).as_posix() for p in pub.rglob("*") if p.is_file())
for pf in pub_files[:80]:
    log(f"  {pf}")
if len(pub_files) > 80:
    log(f"  ... ({len(pub_files) - 80} more)")
# Specifically check for p0__msrvtt_orig and p0__videoufo_full
log("\n--- Matching p0 msrvtt_orig / videoufo_full in public_artifacts ---")
for pf in pub_files:
    if ("msrvtt_orig" in pf or "videoufo_full" in pf) and ("p0__" in pf or "original" in pf):
        log(f"  {pf} ({(pub / pf).stat().st_size} bytes)")

# 3. ALL_EXPERIMENT_RESULTS.json
all_exp = json.loads((LIVE / "ALL_EXPERIMENT_RESULTS.json").read_text(encoding="utf-8"))
results = all_exp.get("results", [])
log(f"\n=== 4. ALL_EXPERIMENT_RESULTS.json ({len(results)} results) ===")
if results:
    log(f"  Sample entry keys: {list(results[0].keys())}")
for i, r in enumerate(results, 1):
    tid = r.get("task_id")
    ph = r.get("phase")
    st = r.get("status")
    db = r.get("database")
    rk = r.get("ranking") or r.get("method")
    k = r.get("k")
    sp = r.get("metrics_splits") or {}
    # check metric keys
    m2990 = sp.get("test2990") or r.get("test2990") or {}
    m2690 = sp.get("test2690") or r.get("test2690") or {}
    mdev = sp.get("dev300") or r.get("dev300") or {}
    c1 = r.get("CIDEr")
    log(f"  {i:2d}. {tid} | ph={ph} st={st} db={db} rk={rk} k={k} | CIDEr={c1} | 2990={m2990.get('CIDEr')} | 2690={m2690.get('CIDEr')} | dev300={mdev.get('CIDEr')}")

# 4. STATISTICAL_RESULTS.json key entries
stat = json.loads((LIVE / "STATISTICAL_RESULTS.json").read_text(encoding="utf-8"))
log("\n=== 5. STATISTICAL_RESULTS.json (CONF_1, CONF_2, sensitivity_test2690) ===")
for k in ("CONF_1_FULL_VS_ORIG_K7", "CONF_2_DB_X_K5_TO_K7"):
    log(f"  confirmatory[{k}]: {json.dumps(stat['confirmatory_available_subset'].get(k), ensure_ascii=False)}")
for k, v in stat.get("sensitivity_test2690", {}).items():
    log(f"  sensitivity_test2690[{k}]: {json.dumps(v, ensure_ascii=False)[:600]}")

# 5. CURRENT_STATUS_ZH.md & P2_RECOVERY_RECEIPT.json
log("\n=== 6. CURRENT_STATUS_ZH.md ===")
log((LIVE / "CURRENT_STATUS_ZH.md").read_text(encoding="utf-8"))

log("\n=== 7. P2_RECOVERY_RECEIPT.json (summary) ===")
p2rec = json.loads((LIVE / "P2_RECOVERY_RECEIPT.json").read_text(encoding="utf-8"))
log(json.dumps(p2rec, ensure_ascii=False, indent=2)[:2500])

# 6. All 40 cases summary from ALL_CASES.json
all_cases = json.loads((RCA / "ALL_CASES.json").read_text(encoding="utf-8"))["cases"]
log("\n=== 8. ALL 40 CASES COMPLETE SUMMARY ===")
for i, c in enumerate(all_cases, 1):
    sc = c["sample_cider"]
    fg = c["final_generated_captions"]
    log(f"  {i:2d}. {c['video_id']:9s} | {c['group']:18s} | rep={str(c['is_representative']):5s} | k5: MSR={sc['msrvtt_k5']:.4f} VUFO={sc['videoufo_k5']:.4f} d={sc['delta_k5']:+.4f} | k7: d={sc['delta_k7']:+.4f} | MSR_cap={fg['msrvtt_k5']!r} | VUFO_cap={fg['videoufo_k5']!r}")

# 7. Detailed dump of 8 representative cases (GT, reranked Top-7, raw Top-5, final captions k5 & k7, features)
rep_ids = ["video9141", "video9422", "video7711", "video7361", "video7846", "video9145", "video7011", "video7012"]
by_id = {c["video_id"]: c for c in all_cases}
log("\n=== 9. 8 REPRESENTATIVE CASES COMPLETE VERBATIM DUMP ===")
for vid in rep_ids:
    c = by_id[vid]
    log(f"\n==================== {vid} ({c['group']}) ====================")
    log(f"  video_probe: {c['video_probe']}")
    log(f"  sample_cider: {c['sample_cider']}")
    log(f"  final_generated_captions: {json.dumps(c['final_generated_captions'], ensure_ascii=False)}")
    log(f"  GT captions (first 6 of {len(c['official_gt_captions'])}):")
    for gi, g in enumerate(c["official_gt_captions"][:6], 1):
        log(f"    GT{gi}: {g}")
    for db in ("msrvtt", "videoufo"):
        r = c["retrieval"][db]
        log(f"  [{db.upper()}] retrieval keys: {list(r.keys())}")
        # inspect reranked top-7
        rr_list = r.get("reranked_top7") or r.get("reranked_top20") or r.get("reranked") or []
        raw_list = r.get("raw_top20") or r.get("raw_top7") or r.get("raw") or []
        log(f"    reranked (len={len(rr_list)}), first 7:")
        for idx, item in enumerate(rr_list[:7], 1):
            log(f"      R{idx}: {json.dumps(item, ensure_ascii=False)}")
        log(f"    raw_top20 (len={len(raw_list)}), first 5:")
        for idx, item in enumerate(raw_list[:5], 1):
            log(f"      Raw{idx}: {json.dumps(item, ensure_ascii=False)}")
    log(f"  evidence_features k5: MSR={c['evidence_features']['msrvtt'].get('k5')} | VUFO={c['evidence_features']['videoufo'].get('k5')}")
    log(f"  gen_features k5: MSR={c['generated_caption_features']['msrvtt'].get('k5')} | VUFO={c['generated_caption_features']['videoufo'].get('k5')}")

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {OUT} ({len(lines)} lines)")
