#!/usr/bin/env python3
"""Incrementally build public-safe compressed prediction/metrics/receipt artifacts.

Only COMPLETE_VERIFIED tasks with valid metrics are included.  Files are gzip-compressed
with mtime=0 for deterministic bytes; an index records source/output SHA-256 so repeated
30-minute runs only add newly completed tasks.
"""
from __future__ import annotations

import lzma
import hashlib
import json
import os
import shutil
from pathlib import Path

RT = Path(os.environ.get("UARCAP_V3_RUNTIME", "/home/bn/uarcap_v3_runtime"))
LS = RT / "live_status"
PUB = LS / "public_artifacts"
IDX = PUB / "index.json"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def xz_bytes(src: Path, dst: Path):
    """Deterministic xz compression (no timestamps; preset 6)."""
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(lzma.compress(src.read_bytes(), preset=6))
    tmp.replace(dst)


def main():
    tasks = json.loads((LS / "TASK_STATUS_FULL.json").read_text())["tasks"]
    old = json.loads(IDX.read_text()) if IDX.exists() else {"entries": {}}
    old_entries = old.get("entries", {})
    entries = {}
    for t in tasks:
        tid = t["task_id"]
        if t["state"] != "COMPLETE_VERIFIED" or not (t.get("n_eval_samples") or 0):
            continue
        src_pred = Path(t["prediction_path"]) if t.get("prediction_path") else None
        src_met = Path(t["metrics_path"]) if t.get("metrics_path") else None
        src_rec = Path(t["receipt_path"]) if t.get("receipt_path") else None
        if not src_pred or not src_pred.exists() or not src_met or not src_met.exists():
            continue
        psha = sha(src_pred)
        prev = old_entries.get(tid)
        out_pred = PUB / "predictions" / f"{tid}.json.xz"
        out_met = PUB / "metrics" / f"{tid}.METRICS_SPLITS.json.xz"
        out_rec = PUB / "receipts" / f"{tid}.RUN_RECEIPT.json"
        reuse = (prev and prev.get("source_prediction_sha256") == psha
                 and out_pred.exists() and prev.get("prediction_xz_sha256") == sha(out_pred)
                 and out_met.exists() and prev.get("metrics_xz_sha256") == sha(out_met)
                 and ((not src_rec) or (out_rec.exists() and prev.get("receipt_sha256") == sha(out_rec))))
        if not reuse:
            out_pred.parent.mkdir(parents=True, exist_ok=True)
            out_met.parent.mkdir(parents=True, exist_ok=True)
            out_rec.parent.mkdir(parents=True, exist_ok=True)
            xz_bytes(src_pred, out_pred)
            xz_bytes(src_met, out_met)
            if src_rec and src_rec.exists():
                shutil.copy2(src_rec, out_rec)
        entries[tid] = {
            "task_id": tid, "phase": t["phase"], "database": t.get("database"),
            "ranking": t.get("ranking"), "k": t.get("k"),
            "filter_method": t.get("filter_method"), "adaptive_policy": t.get("adaptive_policy"),
            "chain_id": t.get("chain_id"), "split": "test2990",
            "n_rows": t.get("n_rows"),
            "source_prediction_path": str(src_pred),
            "source_prediction_sha256": psha,
            "prediction_xz": str(out_pred.relative_to(PUB)),
            "prediction_xz_bytes": out_pred.stat().st_size,
            "prediction_xz_sha256": sha(out_pred),
            "metrics_xz": str(out_met.relative_to(PUB)),
            "metrics_xz_bytes": out_met.stat().st_size,
            "metrics_xz_sha256": sha(out_met),
            "receipt": str(out_rec.relative_to(PUB)) if out_rec.exists() else None,
            "receipt_sha256": sha(out_rec) if out_rec.exists() else None,
            "reused_from_previous_build": bool(reuse),
        }
    for legacy in list((PUB / "predictions").glob("*.json.gz")) + list((PUB / "metrics").glob("*.json.gz")):
        try:
            legacy.unlink()
        except OSError:
            pass
    idx = {"schema": "uarcap_v3.public_artifacts_index.v1",
           "generated_utc": __import__("datetime").datetime.now(
               __import__("datetime").timezone.utc).isoformat(),
           "note": "Predictions and split metrics are xz-compressed deterministically; "
                   "raw files remain on the server. All content is caption/metric data only.",
           "n_entries": len(entries), "entries": entries}
    tmp = IDX.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(idx, indent=2) + "\n")
    tmp.replace(IDX)
    sums = []
    for p in sorted(PUB.rglob("*")):
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "index.json"):
            sums.append(f"{sha(p)}  {p.relative_to(PUB)}")
    (PUB / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    new = sum(1 for e in entries.values() if not e["reused_from_previous_build"])
    print(f"public artifacts: entries={len(entries)} rebuilt={new}")


if __name__ == "__main__":
    main()
