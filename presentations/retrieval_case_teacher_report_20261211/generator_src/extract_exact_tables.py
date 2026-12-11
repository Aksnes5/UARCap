import json
import lzma
from pathlib import Path
import numpy as np

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
LIVE = BASE / "source_repo" / "research" / "uarcap_v3_live_status"
PUB = LIVE / "public_artifacts"
RCA = LIVE / "retrieval_case_analysis"

def load_xz_json(path: Path):
    with lzma.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)

# 1. Inspect METRICS_SPLITS structure for k5
msr_k5 = load_xz_json(PUB / "metrics" / "p0__msrvtt_orig__original__k5.METRICS_SPLITS.json.xz")
vufo_k5 = load_xz_json(PUB / "metrics" / "p0__videoufo_full__original__k5.METRICS_SPLITS.json.xz")
msr_k7 = load_xz_json(PUB / "metrics" / "p0__msrvtt_orig__original__k7.METRICS_SPLITS.json.xz")
vufo_k7 = load_xz_json(PUB / "metrics" / "p0__videoufo_full__original__k7.METRICS_SPLITS.json.xz")

print("METRICS_SPLITS top keys:", list(msr_k5.keys()))
s2690_m5 = msr_k5["splits"]["test2690"]
print("test2690 keys:", list(s2690_m5.keys()))

# Extract exact 2690 per-sample CIDEr deltas
pm5 = msr_k5["splits"]["test2690"]["per_sample_cider"]
pv5 = vufo_k5["splits"]["test2690"]["per_sample_cider"]
pm7 = msr_k7["splits"]["test2690"]["per_sample_cider"]
pv7 = vufo_k7["splits"]["test2690"]["per_sample_cider"]

assert set(pm5.keys()) == set(pv5.keys()) and len(pm5) == 2690
vids = sorted(pm5.keys())
deltas_k5 = np.array([pv5[v] - pm5[v] for v in vids], dtype=float)
deltas_k7 = np.array([pv7[v] - pm7[v] for v in vids], dtype=float)

print(f"k5 verification: n={len(deltas_k5)}, mean={deltas_k5.mean():.6f}, std={deltas_k5.std():.6f}, "
      f"pos={(deltas_k5 > 1e-12).sum()}, neg={(deltas_k5 < -1e-12).sum()}, zero={(np.abs(deltas_k5) <= 1e-12).sum()}")
print(f"k5 quantiles p1/p5/p10/p25/p50/p75/p90/p95/p99:",
      [round(float(np.percentile(deltas_k5, q)), 6) for q in [1, 5, 10, 25, 50, 75, 90, 95, 99]])
print(f"k7 verification: n={len(deltas_k7)}, mean={deltas_k7.mean():.6f}, std={deltas_k7.std():.6f}, "
      f"pos={(deltas_k7 > 1e-12).sum()}, neg={(deltas_k7 < -1e-12).sum()}, zero={(np.abs(deltas_k7) <= 1e-12).sum()}")

# Check exact identical captions vs zero delta_k5!
# Notice TEACHER_REPORT_ZH said 52.5% identical caption (1413/2690 = 52.5279%) vs delta==0 (1414/2690 = 52.565%)!
# Let's check predictions to explain that exact 1-sample difference!
pred_m5 = load_xz_json(PUB / "predictions" / "p0__msrvtt_orig__original__k5.json.xz")
pred_v5 = load_xz_json(PUB / "predictions" / "p0__videoufo_full__original__k5.json.xz")
print("pred type:", type(pred_m5).__name__, "sample:", list(pred_m5.items())[:2] if isinstance(pred_m5, dict) else pred_m5[:2])
def to_cap_map(p):
    out = {}
    for x in p:
        key = x.get("image_name") or x.get("video_id") or x.get("image_id")
        stem = Path(key).stem
        cap = x.get("prediction") or x.get("caption")
        out[key] = cap
        out[stem] = cap
    return out
cm5 = to_cap_map(pred_m5)
cv5 = to_cap_map(pred_v5)
identical_cnt = sum(1 for v in vids if cm5[v].strip().lower() == cv5[v].strip().lower())
diff_but_zero = [v for v in vids if abs(pv5[v] - pm5[v]) <= 1e-12 and cm5[v].strip().lower() != cv5[v].strip().lower()]
print(f"Exact identical caption count at k5: {identical_cnt}/2690 ({identical_cnt/2690:.6f}), diff-text-but-zero-delta={len(diff_but_zero)}: {[(v, cm5[v], cv5[v], pm5[v], pv5[v]) for v in diff_but_zero]}")

# 2. Extract complete P0 28 runs from ALL_EXPERIMENT_RESULTS.json + full test2690 metrics from METRICS_SPLITS.json.xz
all_exp = json.loads((LIVE / "ALL_EXPERIMENT_RESULTS.json").read_text(encoding="utf-8"))["results"]
p0_table = []
for r in all_exp:
    if r["phase"] == "P0":
        tid = r["task_id"]
        ms = load_xz_json(PUB / "metrics" / f"{tid}.METRICS_SPLITS.json.xz")
        m2990 = ms["splits"]["test2990"]["metrics"] if "metrics" in ms["splits"]["test2990"] else ms["splits"]["test2990"]
        m2690 = ms["splits"]["test2690"]["metrics"] if "metrics" in ms["splits"]["test2690"] else ms["splits"]["test2690"]
        p0_table.append({
            "task_id": tid,
            "database": r["database"],
            "k": r["k"],
            "test2990": {k: m2990.get(k) for k in ["CIDEr", "Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L"]},
            "test2690": {k: m2690.get(k) for k in ["CIDEr", "Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L"]},
            "prediction_sha256": r.get("prediction_sha256"),
            "gpu_hours": r.get("gpu_hours"),
        })

p0_table.sort(key=lambda x: (
    ["msrvtt_orig", "videoufo_10k", "videoufo_50k", "videoufo_100k", "videoufo_250k", "videoufo_500k", "videoufo_full"].index(x["database"]),
    x["k"]
))
print("\n=== P0 ALL 28 RUNS (test2690 & test2990 CIDEr*100) ===")
for row in p0_table:
    c29 = row["test2990"]["CIDEr"] * 100
    c26 = row["test2690"]["CIDEr"] * 100
    b4 = row["test2690"]["Bleu_4"] * 100
    met = row["test2690"]["METEOR"] * 100
    rl = row["test2690"]["ROUGE_L"] * 100
    print(f"  {row['database']:14s} k={row['k']} | 2690 CIDEr={c26:6.3f} B4={b4:5.2f} MET={met:5.2f} RL={rl:5.2f} | 2990 CIDEr={c29:6.3f}")

# 3. Inspect P0 RUN_RECEIPT.json for msrvtt k5 & videoufo full k5
rec_m5 = json.loads((PUB / "receipts" / "p0__msrvtt_orig__original__k5.RUN_RECEIPT.json").read_text(encoding="utf-8"))
rec_v5 = json.loads((PUB / "receipts" / "p0__videoufo_full__original__k5.RUN_RECEIPT.json").read_text(encoding="utf-8"))
print("\n=== RUN_RECEIPT KEYS (msr k5) ===", list(rec_m5.keys()))
print(json.dumps({k: rec_m5[k] for k in list(rec_m5.keys()) if k not in ("metrics_splits",)}, ensure_ascii=False, indent=2)[:1500])
print("\n=== RUN_RECEIPT (vufo full k5) ===")
print(json.dumps({k: rec_v5[k] for k in list(rec_v5.keys()) if k not in ("metrics_splits",)}, ensure_ascii=False, indent=2)[:1500])

# 4. Inspect P2_GATE_RESULT.json key fields
p2_gate = json.loads((LIVE / "P2_GATE_RESULT.json").read_text(encoding="utf-8"))
print("\n=== P2_GATE_RESULT.json ===")
print(json.dumps(p2_gate, ensure_ascii=False, indent=2)[:3500])

# Save compact chart_data.json for charting & PPT
chart_data = {
    "deltas_k5": [round(float(x), 6) for x in deltas_k5],
    "deltas_k7": [round(float(x), 6) for x in deltas_k7],
    "identical_caption_count_k5": identical_cnt,
    "diff_text_zero_delta_k5": [
        {"video_id": v, "msr_cap": cm5[v], "vufo_cap": cv5[v], "msr_cider": pm5[v], "vufo_cider": pv5[v]}
        for v in diff_but_zero
    ],
    "p0_table": p0_table,
    "receipt_msr_k5": rec_m5,
    "receipt_vufo_k5": rec_v5,
    "p2_gate": p2_gate,
}
out_p = BASE / "scripts" / "chart_data.json"
out_p.write_text(json.dumps(chart_data, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nSaved {out_p}")
