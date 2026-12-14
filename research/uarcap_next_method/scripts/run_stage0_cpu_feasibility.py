#!/usr/bin/env python3
"""Stage 0 Automated CPU Asset & Feasibility Gate Runner.

Executes strictly on CPU without loading GPU models or altering V3 state:
1. Source-isolated data splitting (`SOURCE_SPLIT_MANIFEST.json`) + leakage audit.
2. Real-tokenizer prompt budget coverage audit (`TOKEN_BUDGET_AUDIT.json`).
3. Consolidated Stage 0 gate (`FEASIBILITY_GATE.json`) with PASS/FAILED/BLOCKED/UNVERIFIED.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from uarcap_next.common.atomic_io import atomic_write_json, load_json, utc_now_iso
from uarcap_next.common.source_isolation import VideoSourceRecord, create_source_isolated_splits
from uarcap_next.common.token_budget import audit_token_budget_feasibility, load_production_prompt_tokenizer


def _build_dry_run_fixture(n_sources: int = 128) -> tuple[list[VideoSourceRecord], dict[str, list[str]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    records: list[VideoSourceRecord] = []
    base_caps: dict[str, list[str]] = {}
    indb: dict[str, list[dict[str, Any]]] = {}
    crossdb: dict[str, list[dict[str, Any]]] = {}
    for i in range(n_sources):
        vid = f"video_synth_{i:04d}"
        records.append(
            VideoSourceRecord(
                video_id=vid,
                split_origin="msrvtt_train",
                source_id=f"YT_SYNTH_{i:04d}",
                start_time=0.0,
                end_time=12.0,
            )
        )
        base_caps[vid] = [
            "a person is walking down a quiet street during the afternoon",
            "a man talks to the camera inside a bright kitchen room",
            "two people play sports on an outdoor green grass field",
            "someone is cooking vegetables in a large silver metal pan",
            "a group of friends laugh together while sitting on a sofa",
        ]
        indb[vid] = [
            {"video_id": f"video_synth_{(i + j) % n_sources:04d}", "caption": f"a person walks on a street {j}", "sim": 0.45 - 0.01 * j}
            for j in range(1, 12)
        ]
        crossdb[vid] = [
            {"video_id": f"ufo_synth_{i}_{j}", "caption": f"a man walks down a road {j}", "sim": 0.44 - 0.01 * j}
            for j in range(1, 12)
        ]
    return records, base_caps, indb, crossdb


def run_stage0(
    output_dir: Path,
    *,
    metadata_json: Path | None = None,
    base_ext_json: Path | None = None,
    indb_pool_json: Path | None = None,
    crossdb_pool_json: Path | None = None,
    vicuna_dir: Path | None = None,
    dry_run: bool = False,
    seed: int = 20261214,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        records, base_caps, indb_pool, crossdb_pool = _build_dry_run_fixture(n_sources=128)
        split_counts = {"probe_96": 32, "train_512": 48, "dev_300": 24, "replication_300": 24}
        tokenizer = load_production_prompt_tokenizer(None, allow_local_proxy=True)
    else:
        if metadata_json is None or not metadata_json.exists():
            gate = {
                "schema_version": "uarcap_next_stage0_gate_v1",
                "created_at_utc": utc_now_iso(),
                "overall_status": "BLOCKED",
                "reason": f"Missing real metadata_json: {metadata_json}",
            }
            atomic_write_json(output_dir / "FEASIBILITY_GATE.json", gate)
            return gate
        raw_meta = load_json(metadata_json)
        records = raw_meta["videos"] if isinstance(raw_meta, dict) and "videos" in raw_meta else raw_meta
        split_counts = {"probe_96": 96, "train_512": 512, "dev_300": 300, "replication_300": 300}
        base_caps = load_json(base_ext_json) if (base_ext_json and base_ext_json.exists()) else {}
        indb_pool = load_json(indb_pool_json) if (indb_pool_json and indb_pool_json.exists()) else {}
        crossdb_pool = load_json(crossdb_pool_json) if (crossdb_pool_json and crossdb_pool_json.exists()) else {}
        tokenizer = load_production_prompt_tokenizer(vicuna_dir, allow_local_proxy=False)

    manifest = create_source_isolated_splits(records, split_source_counts=split_counts, seed=seed)
    atomic_write_json(output_dir / "SOURCE_SPLIT_MANIFEST.json", manifest)

    probe_vids = manifest["splits_videos"].get("probe_96", [])
    budget_audit = audit_token_budget_feasibility(
        video_ids=probe_vids,
        base_captions_by_vid=base_caps,
        in_db_pool_by_vid=indb_pool,
        cross_db_pool_by_vid=crossdb_pool,
        tokenizer=tokenizer,
    )
    atomic_write_json(output_dir / "TOKEN_BUDGET_AUDIT.json", budget_audit)

    checks = {
        "source_isolation": manifest["status"],
        "token_budget_coverage": budget_audit["status"],
        "tokenizer_is_real_vicuna": "PASS" if tokenizer.is_real_vicuna else "UNVERIFIED",
    }
    if dry_run:
        overall = "UNVERIFIED_DRY_RUN_PASS" if (manifest["status"] == "PASS" and budget_audit["status"] == "PASS") else "FAILED"
    elif manifest["status"] == "PASS" and budget_audit["status"] == "PASS" and tokenizer.is_real_vicuna:
        overall = "PASS"
    else:
        overall = "FAILED"

    gate = {
        "schema_version": "uarcap_next_stage0_gate_v1",
        "created_at_utc": utc_now_iso(),
        "dry_run": dry_run,
        "overall_status": overall,
        "checks": checks,
        "manifest_sha256": manifest["manifest_sha256"],
        "budget_audit_sha256": budget_audit["audit_sha256"],
    }
    atomic_write_json(output_dir / "FEASIBILITY_GATE.json", gate)
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 0 CPU source-isolation and token-budget gate.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path, default=None)
    parser.add_argument("--base-ext-json", type=Path, default=None)
    parser.add_argument("--indb-pool-json", type=Path, default=None)
    parser.add_argument("--crossdb-pool-json", type=Path, default=None)
    parser.add_argument("--vicuna-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    gate = run_stage0(
        args.output_dir,
        metadata_json=args.metadata_json,
        base_ext_json=args.base_ext_json,
        indb_pool_json=args.indb_pool_json,
        crossdb_pool_json=args.crossdb_pool_json,
        vicuna_dir=args.vicuna_dir,
        dry_run=args.dry_run,
        seed=args.seed,
    )
    print(f"[STAGE0] overall_status={gate['overall_status']} checks={gate.get('checks')}")
    return 0 if gate["overall_status"] in {"PASS", "UNVERIFIED_DRY_RUN_PASS"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
