import csv
import hashlib
import json
import os
from pathlib import Path

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
REPO = BASE / "source_repo"
LIVE = REPO / "research" / "uarcap_v3_live_status"
RCA = LIVE / "retrieval_case_analysis"
OUT_TXT = BASE / "scripts" / "inspection_report.txt"
OUT_JSON = BASE / "scripts" / "verified_data_dump.json"

lines = []
def log(s=""):
    lines.append(str(s))

log("=== 1. DIRECTORY LISTING: uarcap_v3_live_status ===")
for p in sorted(LIVE.iterdir()):
    kind = "DIR " if p.is_dir() else "FILE"
    size = p.stat().st_size if p.is_file() else sum(1 for _ in p.rglob("*"))
    log(f"  [{kind}] {p.name} ({size})")

log("\n=== 2. DIRECTORY LISTING: retrieval_case_analysis ===")
for p in sorted(RCA.iterdir()):
    kind = "DIR " if p.is_dir() else "FILE"
    size = p.stat().st_size if p.is_file() else sum(1 for _ in p.rglob("*"))
    log(f"  [{kind}] {p.name} ({size})")

log("\n=== 3. SHA256SUMS.txt VERIFICATION ===")
sha_file = RCA / "SHA256SUMS.txt"
sha_raw_pass = 0
sha_lf_pass = 0
sha_fail = []
sha_entries = {}
if sha_file.exists():
    for raw_line in sha_file.read_text(encoding="utf-8").splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        parts = raw_line.split(None, 1)
        if len(parts) != 2:
            continue
        expected, rel = parts[0].lower(), parts[1].strip().lstrip("*").lstrip("./")
        fp = RCA / rel
        if not fp.exists():
            sha_fail.append((rel, "MISSING", expected, None))
            continue
        data = fp.read_bytes()
        h_raw = hashlib.sha256(data).hexdigest()
        h_lf = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        sha_entries[rel] = {"expected": expected, "actual_raw": h_raw, "actual_lf": h_lf}
        if h_raw == expected:
            sha_raw_pass += 1
        elif h_lf == expected:
            sha_lf_pass += 1
        else:
            sha_fail.append((rel, "MISMATCH", expected, h_raw))
    log(f"  Total entries: {len(sha_entries)}, raw_pass={sha_raw_pass}, lf_normalized_pass={sha_lf_pass}, fail={len(sha_fail)}")
    for item in sha_fail[:20]:
        log(f"  FAIL: {item}")
else:
    log("  SHA256SUMS.txt missing!")

log("\n=== 4. RETRIEVAL_DISTRIBUTION_STATS.json ===")
dist = json.loads((RCA / "RETRIEVAL_DISTRIBUTION_STATS.json").read_text(encoding="utf-8"))
log(f"  Top-level keys: {list(dist.keys())}")
for k, v in dist.items():
    if isinstance(v, dict):
        log(f"  [{k}] keys ({len(v)}): {list(v.keys())[:25]}")
    elif isinstance(v, list):
        log(f"  [{k}] list len={len(v)}")
    else:
        log(f"  [{k}] = {v}")

# Print detailed structure of each top-level section except huge arrays
def summarize_obj(obj, prefix="  ", depth=0):
    if depth > 4:
        log(f"{prefix}...")
        return
    if isinstance(obj, dict):
        for kk, vv in obj.items():
            if isinstance(vv, (int, float, str, bool)) or vv is None:
                log(f"{prefix}{kk}: {vv}")
            elif isinstance(vv, list):
                if len(vv) <= 15 and all(isinstance(x, (int, float, str)) for x in vv):
                    log(f"{prefix}{kk}: {vv}")
                else:
                    log(f"{prefix}{kk}: list(len={len(vv)}), sample={vv[:3]}")
            elif isinstance(vv, dict):
                log(f"{prefix}{kk}:")
                summarize_obj(vv, prefix + "  ", depth + 1)
    else:
        log(f"{prefix}{obj}")

log("\n--- Full RETRIEVAL_DISTRIBUTION_STATS summary ---")
summarize_obj(dist, "  ", 0)

log("\n=== 5. ALL_CASES.json & ALL_CASES.csv ===")
all_cases_raw = json.loads((RCA / "ALL_CASES.json").read_text(encoding="utf-8"))
log(f"  ALL_CASES.json type={type(all_cases_raw).__name__}")
if isinstance(all_cases_raw, dict):
    log(f"  Top-level keys: {list(all_cases_raw.keys())}")
    cases_list = all_cases_raw.get("cases", [])
else:
    cases_list = all_cases_raw
log(f"  Number of cases: {len(cases_list)}")
if cases_list:
    log(f"  Case[0] keys: {list(cases_list[0].keys())}")

rep_ids = ["video9141", "video9422", "video7711", "video7361", "video7846", "video9145", "video7011", "video7012"]
cases_by_id = {c["video_id"]: c for c in cases_list}

log("\n--- All 40 cases compact index ---")
for i, c in enumerate(cases_list, 1):
    vid = c.get("video_id")
    grp = c.get("group") or c.get("sampling_group") or c.get("category")
    # inspect k5 metrics
    k5 = c.get("k5") or {}
    k7 = c.get("k7") or {}
    d5 = c.get("delta_cider_k5", k5.get("delta_cider"))
    m5 = c.get("msr_cider_k5", k5.get("msr_cider"))
    v5 = c.get("vufo_cider_k5", k5.get("vufo_cider"))
    d7 = c.get("delta_cider_k7", k7.get("delta_cider"))
    log(f"  {i:2d}. {vid} | grp={grp} | k5: MSR={m5} VUFO={v5} delta={d5} | k7 delta={d7}")

log("\n--- Detailed inspection of Case 0 structure ---")
c0 = cases_by_id["video9141"]
for k, v in c0.items():
    if isinstance(v, dict):
        log(f"  c0[{k}] keys: {list(v.keys())}")
    elif isinstance(v, list):
        log(f"  c0[{k}] list len={len(v)}, elem0={str(v[0])[:160] if v else None}")
    else:
        log(f"  c0[{k}] = {v}")

# Check keyframes for all 8 representative cases
kf_dir = RCA / "keyframes"
log("\n=== 6. KEYFRAMES CHECK FOR 8 REPRESENTATIVE CASES ===")
for vid in rep_ids:
    kfs = sorted(kf_dir.glob(f"{vid}*"))
    log(f"  {vid}: {len(kfs)} files -> {[p.name for p in kfs]}")

log("\n=== 7. EVIDENCE_MANIFEST.json ===")
ev = json.loads((RCA / "EVIDENCE_MANIFEST.json").read_text(encoding="utf-8"))
log(f"  Keys: {list(ev.keys())}")
for k, v in ev.items():
    if k in ("keyframes", "cases"):
        log(f"  [{k}]: len={len(v)}")
    else:
        log(f"  [{k}]: {json.dumps(v, ensure_ascii=False)[:1500]}")

log("\n=== 8. ALL_EXPERIMENT_RESULTS.json ===")
all_exp = json.loads((LIVE / "ALL_EXPERIMENT_RESULTS.json").read_text(encoding="utf-8"))
log(f"  Keys: {list(all_exp.keys())}")
runs = all_exp.get("runs") or all_exp.get("experiments") or []
log(f"  Total runs: {len(runs)}")
if isinstance(runs, list):
    for idx, r in enumerate(runs):
        tid = r.get("task_id") or r.get("id") or r.get("name")
        st = r.get("status")
        db = r.get("database") or r.get("db")
        rk = r.get("ranking") or r.get("method")
        kk = r.get("k")
        m2990 = (r.get("metrics_splits") or {}).get("test2990") or r.get("metrics_test2990") or r.get("metrics") or {}
        m2690 = (r.get("metrics_splits") or {}).get("test2690") or r.get("metrics_test2690") or {}
        mdev = (r.get("metrics_splits") or {}).get("dev300") or r.get("metrics_dev300") or {}
        c2990 = m2990.get("CIDEr")
        c2690 = m2690.get("CIDEr")
        cdev = mdev.get("CIDEr")
        log(f"  [{idx+1:2d}] {tid} | st={st} | db={db} rk={rk} k={kk} | 2990={c2990} | 2690={c2690} | dev300={cdev}")
elif isinstance(runs, dict):
    for tid, r in runs.items():
        st = r.get("status")
        m2990 = (r.get("metrics_splits") or {}).get("test2990") or r.get("metrics") or {}
        m2690 = (r.get("metrics_splits") or {}).get("test2690") or {}
        mdev = (r.get("metrics_splits") or {}).get("dev300") or {}
        log(f"  {tid} | st={st} | 2990={m2990.get('CIDEr')} | 2690={m2690.get('CIDEr')} | dev300={mdev.get('CIDEr')}")

log("\n=== 9. STATISTICAL_RESULTS.json ===")
stat = json.loads((LIVE / "STATISTICAL_RESULTS.json").read_text(encoding="utf-8"))
log(f"  Keys: {list(stat.keys())}")
for k, v in stat.items():
    if isinstance(v, list):
        log(f"  [{k}] list len={len(v)}")
        for item in v[:8]:
            log(f"    - {json.dumps(item, ensure_ascii=False)[:300]}")
    elif isinstance(v, dict):
        log(f"  [{k}] dict keys={list(v.keys())[:20]}")
    else:
        log(f"  [{k}] = {v}")

# Also inspect ALL_CASES.csv header
log("\n=== 10. ALL_CASES.csv HEADER & ROW COUNT ===")
with (RCA / "ALL_CASES.csv").open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    csv_rows = list(reader)
    log(f"  Columns ({len(reader.fieldnames)}): {reader.fieldnames}")
    log(f"  Row count: {len(csv_rows)}")

# Save full verified dump for chart & ppt builders
dump = {
    "sha_summary": {
        "total": len(sha_entries),
        "raw_pass": sha_raw_pass,
        "lf_pass": sha_lf_pass,
        "fail_count": len(sha_fail),
        "entries": sha_entries,
    },
    "rep_cases": {vid: cases_by_id[vid] for vid in rep_ids if vid in cases_by_id},
}
OUT_JSON.write_text(json.dumps(dump, ensure_ascii=False, indent=2), encoding="utf-8")
OUT_TXT.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {OUT_TXT} ({len(lines)} lines) and {OUT_JSON}")
