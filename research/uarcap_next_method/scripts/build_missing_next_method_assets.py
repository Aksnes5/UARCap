#!/usr/bin/env python3
"""Standalone CLI Builder for Missing Q-Former [16,32,768] Caches & Top-20 Retrieval Pools (P1-6)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PKG_ROOT / "src"
for _p in (str(_PKG_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.asset_builders import (
    EXPECTED_QFORMER_SHAPE,
    ensure_frame_qformer_cache,
    ensure_train_retrieval_top20_pool,
)
from uarcap_next.common.atomic_io import atomic_write_json, load_json
from uarcap_next.common.gpu_lock import TaskBudgetGuard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build missing EVCap Q-Former [16,32,768] caches & Top-20 training pools.")
    parser.add_argument("--runtime-config", type=Path, default=None)
    parser.add_argument("--output-report", type=Path, default=None)
    parser.add_argument("--max-gpu-hours", type=float, default=1.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "qformer"
            res = ensure_frame_qformer_cache(
                ["vid_0", "vid_1"],
                cdir,
                extract_fn=lambda _v: np.zeros((16, 4, 8), dtype=np.float16),
                expected_shape=(16, 4, 8),
                budget_guard=TaskBudgetGuard(args.max_gpu_hours),
            )
        print(f"[BUILD_ASSETS_DRY_RUN] status={res['status']} built={res['n_built']} reused={res['n_reused']}")
        return 0

    if args.runtime_config is None or not args.runtime_config.is_file():
        print("[BUILD_ASSETS] --runtime-config is required outside --dry-run.", file=sys.stderr)
        return 2

    rcfg = load_json(args.runtime_config)
    manifest = load_json(rcfg["source_split_manifest_path"])
    req_vids = sorted(
        set(manifest["splits_videos"].get("probe_96", []))
        | set(manifest["splits_videos"].get("train_512", []))
        | set(manifest["splits_videos"].get("dev_300", []))
        | set(manifest["splits_videos"].get("replication_300", []))
    )

    from scripts.run_next_method_gpu_stage import load_real_evcap_model_and_bridge  # type: ignore

    bridge, _ = load_real_evcap_model_and_bridge(rcfg, Path(rcfg["frame_qformer_cache_dir"]).parent)
    q_res = ensure_frame_qformer_cache(
        req_vids,
        rcfg["frame_qformer_cache_dir"],
        visual_tsv_path=rcfg.get("visual_tsv_path"),
        bridge=bridge,
        expected_shape=EXPECTED_QFORMER_SHAPE,
        budget_guard=TaskBudgetGuard(args.max_gpu_hours),
    )

    v2c = manifest["video_to_cluster"]
    indb_res = ensure_train_retrieval_top20_pool(req_vids, rcfg["indb_pool_json"], v2c, pool_label="in_db")
    cross_res = ensure_train_retrieval_top20_pool(req_vids, rcfg["crossdb_pool_json"], v2c, pool_label="cross_db")
    report = {"qformer_cache": q_res, "indb_pool": indb_res, "crossdb_pool": cross_res}
    if args.output_report:
        atomic_write_json(args.output_report, report)
    print(f"[BUILD_ASSETS] qformer={q_res['status']} indb={indb_res['status']} crossdb={cross_res['status']}")
    return 0 if q_res["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
