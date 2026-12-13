#!/usr/bin/env python3
"""Isolated Future GPU/CPU Execution Entrypoint for Candidate Methods (G2 > G1 > G4 > G3).

STRICT ISOLATION GUARANTEES:
  - NEVER touches the frozen production DAG (`TASK_DAG.json` / `DAG_STATE.json`).
  - Refuses to execute GPU inference unless `--authorized-isolated-experiment` is explicitly passed.
  - Supports `--dry-run-cpu` to verify end-to-end CPU dataflow & EVCap retrieval payload generation
    offline on the laptop before any future advisor-authorized GPU run on MSVD / unseen splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from uarcap_v3_next_research.candidates.g2_adaptive_deletion_qfes import (
    G2AdaptiveDeletionConfig,
    build_g2_adaptive_evcap_payload,
)
from uarcap_v3_next_research.reserve_matrix import build_optional_experiment_matrix

CANDIDATE_PRIORITY_ORDER = ("G2", "G1", "G4", "G3")


def build_execution_plan(
    candidate: str,
    *,
    authorized_isolated: bool,
    dry_run_cpu: bool,
    out_dir: Path,
) -> dict[str, Any]:
    if candidate not in CANDIDATE_PRIORITY_ORDER:
        raise ValueError(f"Unsupported candidate: {candidate}. Must be one of {CANDIDATE_PRIORITY_ORDER}")
    if not dry_run_cpu and not authorized_isolated:
        raise PermissionError(
            f"Refusing non-dry-run execution of {candidate}: candidate methods are NOT_AUTHORIZED_FOR_PRODUCTION. "
            "Pass --authorized-isolated-experiment only after explicit advisor approval on an isolated output directory."
        )
    matrix = build_optional_experiment_matrix()
    id_map = {
        "G2": "OPT_G2_ADAPTIVE_DELETION_RATIO_QFES",
        "G1": "OPT_G1_CORE_ENTITY_AWARE_QFES",
        "G4": "OPT_G4_POOL_INVARIANT_STANDARDIZATION",
        "G3": "OPT_G3_DUAL_DB_COMPLEMENTARY_FUSION",
    }
    entry = next(e for e in matrix["experiments"] if e["experiment_id"] == id_map[candidate])
    return {
        "schema": "uarcap_v3.isolated_candidate_execution_plan.v1",
        "candidate": candidate,
        "priority_rank": CANDIDATE_PRIORITY_ORDER.index(candidate) + 1,
        "experiment_id": entry["experiment_id"],
        "method_version": entry["method_version"],
        "mode": "CPU_DRY_RUN" if dry_run_cpu else "AUTHORIZED_ISOLATED_EXECUTION",
        "production_dag_touched": False,
        "out_dir": str(out_dir),
        "controls": entry["controls"],
        "data_split": entry["data_split"],
        "distinct_from_frozen_p5_a3": (
            "G2 adapts intra-sentence deletion ratio r(q) (including r=0.0 zero-prune) at fixed k; "
            "P5-A3 adapts whole-sentence count k in {0,1,3,5,7}."
            if candidate == "G2"
            else "Distinct exploratory candidate"
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated candidate research entrypoint (G2 > G1 > G4 > G3)")
    ap.add_argument("--candidate", choices=CANDIDATE_PRIORITY_ORDER, default="G2")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run CPU dataflow dry-run without GPU")
    ap.add_argument("--authorized-isolated-experiment", action="store_true")
    args = ap.parse_args(argv)

    plan = build_execution_plan(
        args.candidate,
        authorized_isolated=args.authorized_isolated_experiment,
        dry_run_cpu=args.dry_run_cpu,
        out_dir=args.out_dir,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run_cpu and args.candidate == "G2":
        cfg = G2AdaptiveDeletionConfig(mode="zero_prune_tiered_adaptive", allow_zero_prune=True)
        demo_q = [
            {
                "query_id": "demo_compact_indomain",
                "captions": ["a man plays guitar", "person playing guitar", "man strumming guitar", "guitarist plays", "boy plays music"],
                "retrieval_scores": [0.35, 0.34, 0.34, 0.33, 0.33],
                "legal_removable_token_frac": 0.14,
            }
        ]
        plan["cpu_dry_run_payload"] = build_g2_adaptive_evcap_payload(demo_q, cfg, qfes_filter_fn=None)
    (args.out_dir / f"{args.candidate}_execution_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
