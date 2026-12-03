#!/usr/bin/env python3
"""
Deterministic, standalone recomputation script for the Qwen3.5-9B GEN_LETTER
contrast on the nested strict different-source N4_MANIFEST subset (n = 300).

Eliminates any reliance on hand-generated receipt JSONs:
- Reads frozen N4_MANIFEST.jsonl (commit 139e501a, SHA-256 b823e28b...) and
  either the bundled verbatim 600-row slice (qwen35_9b_n4_a0_neg_slice.jsonl)
  or the full 9,077-row frozen prediction archive
  (01_RAW_PREDICTIONS/qwen35_9b/formal_predictions.jsonl, commit fca8fe47,
  SHA-256 9076947e...).
- Joins strictly on (item_id, condition) for condition in {'A0', 'NEG'}.
- Evaluates two-way Cameron-Gelbach-Miller (CGM) variance + cluster-bootstrap
  envelope 95% CI using cgm_stats_lib.multiway_cgm_mean(seed=20261202, n_boot=2000)
  over query source ('Q') and NEG evidence source ('E_NEG').
- Emits evidence_inputs/n4_gen_letter_cgm_receipt.json with full provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cgm_stats_lib


UPSTREAM_FULL_PREDICTIONS_COMMIT = "fca8fe47aa52b7b5b553b2f545f1ec06a1df4fda"
UPSTREAM_FULL_PREDICTIONS_PATH = "01_RAW_PREDICTIONS/qwen35_9b/formal_predictions.jsonl"
UPSTREAM_FULL_PREDICTIONS_SHA256 = "9076947e3dafe9d8af6729d3ae7d24f50537803d4311600232d48a293759eb63"

UPSTREAM_N4_MANIFEST_COMMIT = "139e501a16b2d158216d75ed7ae6122c0983d962"
UPSTREAM_N4_MANIFEST_PATH = "01_PROTOCOL_MANIFESTS/protocol/N4_MANIFEST.jsonl"
UPSTREAM_N4_MANIFEST_SHA256 = "b823e28b2e4a6e85547a81ad5439775e34cd22fc1c544213756845c9ee2aa004"

DEFAULT_SEED = 20261202
DEFAULT_N_BOOT = 2000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def recompute_receipt(
    manifest_path: Path,
    predictions_path: Path,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    manifest_rows = load_jsonl(manifest_path)
    pred_rows = load_jsonl(predictions_path)

    manifest_sha = sha256_file(manifest_path)
    preds_sha = sha256_file(predictions_path)
    cgm_lib_sha = sha256_file(SCRIPT_DIR / "cgm_stats_lib.py")

    # Index predictions strictly by (item_id, condition)
    pred_index: dict[tuple[str, str], dict[str, Any]] = {}
    duplicates = 0
    observed_models: set[str] = set()
    for r in pred_rows:
        cond = str(r.get("condition", ""))
        if cond not in {"A0", "NEG"}:
            continue
        key = (str(r["item_id"]), cond)
        if key in pred_index:
            duplicates += 1
        pred_index[key] = r
        if r.get("model_id"):
            observed_models.add(str(r["model_id"]))

    if duplicates > 0:
        raise ValueError(f"Duplicate (item_id, condition) rows detected: {duplicates}")

    diffs: list[float] = []
    q_clusters: list[str] = []
    neg_clusters: list[str] = []
    a0_correct = 0
    neg_correct = 0
    runtime_errors = 0
    parse_failures = 0

    for item in manifest_rows:
        iid = str(item["item_id"])
        r_a0 = pred_index.get((iid, "A0"))
        r_neg = pred_index.get((iid, "NEG"))
        if r_a0 is None or r_neg is None:
            raise KeyError(f"Missing A0/NEG prediction for item_id={iid}")

        for rec in (r_a0, r_neg):
            if not rec.get("ok", True):
                runtime_errors += 1
            if rec.get("parsed_letter") is None:
                parse_failures += 1

        y_a0 = 1 if bool(r_a0["is_correct"]) else 0
        y_neg = 1 if bool(r_neg["is_correct"]) else 0
        a0_correct += y_a0
        neg_correct += y_neg
        diffs.append(float(y_neg - y_a0))

        q_src = str(item.get("source_id") or item.get("query_source_id") or "").strip()
        if not q_src:
            raise ValueError(f"Missing required query source_id for item_id={iid}")
        neg_raw = item.get("negative_source_id")
        if not neg_raw or not str(neg_raw).strip():
            raise ValueError(f"Missing required negative_source_id for item_id={iid}")
        e_neg_src = str(neg_raw).strip()
        cond_neg_src = str(item.get("conditions", {}).get("NEG", {}).get("evidence_source") or "").strip()
        if not cond_neg_src or cond_neg_src != e_neg_src:
            raise ValueError(
                f"NEG evidence source mismatch for item_id={iid}: "
                f"negative_source_id={e_neg_src!r} vs conditions.NEG.evidence_source={cond_neg_src!r}"
            )
        q_clusters.append(q_src)
        neg_clusters.append(e_neg_src)

    n = len(manifest_rows)
    if n != 300:
        raise ValueError(f"Expected n=300 N4_MANIFEST items, got {n}")
    if runtime_errors != 0 or parse_failures != 0:
        raise ValueError(f"Unexpected errors/parse failures: {runtime_errors}/{parse_failures}")

    stats = cgm_stats_lib.multiway_cgm_mean(
        diffs=diffs,
        cluster_dims={"Q": q_clusters, "E_NEG": neg_clusters},
        n_boot=n_boot,
        seed=seed,
    )

    return {
        "schema": "uarcap_v2_2_1.n4_gen_letter_cgm_receipt.v2",
        "model": "Qwen/Qwen3.5-9B",
        "observed_model_ids": sorted(observed_models),
        "interface": "GEN_LETTER",
        "subset": "N4_MANIFEST (nested strict diff-source n=300)",
        "reproducibility": {
            "recompute_script": "scripts/recompute_n4_gen_letter_cgm.py",
            "stats_library": "scripts/cgm_stats_lib.py",
            "stats_library_sha256": cgm_lib_sha,
            "stats_function": "cgm_stats_lib.multiway_cgm_mean",
            "join_keys": ["item_id", "condition in {A0, NEG}"],
            "cluster_dims": {"Q": "source_id", "E_NEG": "negative_source_id (verified == conditions.NEG.evidence_source)"},
            "random_seed": seed,
            "n_boot": n_boot,
            "upstream_n4_manifest_commit": UPSTREAM_N4_MANIFEST_COMMIT,
            "upstream_n4_manifest_path": UPSTREAM_N4_MANIFEST_PATH,
            "upstream_n4_manifest_sha256": UPSTREAM_N4_MANIFEST_SHA256,
            "upstream_full_predictions_commit": UPSTREAM_FULL_PREDICTIONS_COMMIT,
            "upstream_full_predictions_path": UPSTREAM_FULL_PREDICTIONS_PATH,
            "upstream_full_predictions_sha256": UPSTREAM_FULL_PREDICTIONS_SHA256,
            "input_manifest_file": manifest_path.name,
            "input_manifest_sha256": manifest_sha,
            "input_predictions_file": predictions_path.name,
            "input_predictions_sha256": preds_sha,
            "cli_entry": "python scripts/recompute_n4_gen_letter_cgm.py --root .",
        },
        "source_n4_manifest_sha256": manifest_sha,
        "source_qwen35_9b_formal_predictions_sha256": UPSTREAM_FULL_PREDICTIONS_SHA256,
        "source_commit_p0_raw": UPSTREAM_FULL_PREDICTIONS_COMMIT,
        "source_commit_n4_manifest": UPSTREAM_N4_MANIFEST_COMMIT,
        "integrity": {
            "joined_items": n,
            "duplicates": duplicates,
            "runtime_errors": runtime_errors,
            "parse_failures": parse_failures,
        },
        "n": n,
        "A0_correct": a0_correct,
        "A0_accuracy": a0_correct / n,
        "NEG_correct": neg_correct,
        "NEG_accuracy": neg_correct / n,
        "GEN_NEG_minus_A0_cgm": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute Qwen3.5-9B GEN_LETTER CGM stats on N4_MANIFEST (n=300).")
    parser.add_argument("--root", type=Path, default=SCRIPT_DIR.parent)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    args = parser.parse_args()

    root = args.root.resolve()
    ev = root / "evidence_inputs"
    manifest_path = args.manifest.resolve() if args.manifest else (ev / "N4_MANIFEST.jsonl")
    predictions_path = args.predictions.resolve() if args.predictions else (ev / "qwen35_9b_n4_a0_neg_slice.jsonl")
    out_path = args.output.resolve() if args.output else (ev / "n4_gen_letter_cgm_receipt.json")

    receipt = recompute_receipt(manifest_path, predictions_path, seed=args.seed, n_boot=args.n_boot)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    st = receipt["GEN_NEG_minus_A0_cgm"]
    print(
        f"Recomputed {out_path.name}: A0={receipt['A0_accuracy']*100:.2f}% "
        f"NEG={receipt['NEG_accuracy']*100:.2f}% est={st['estimate']*100:+.2f} pp "
        f"SE={st['se_cgm']*100:.4f} pp CI=[{st['ci95_cluster_bootstrap_envelope'][0]*100:.2f}, "
        f"{st['ci95_cluster_bootstrap_envelope'][1]*100:.2f}] p={st['p_display']}"
    )


if __name__ == "__main__":
    main()
