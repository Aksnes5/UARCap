#!/usr/bin/env python3
"""P5 CONF8 Eligibility Verifier (Section 4.2).

Enforces the strict protocol rule:
  CONF8's strongest fixed-k baseline MUST be selected strictly on same-condition `dev300`
  results (never on `test2690`). If any required fixed-k `dev300` asset is missing, CONF8
  MUST NOT be declared complete.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from uarcap_qfes.atomic_io import atomic_write_json, load_json, utc_now_iso

P5_DATABASES: tuple[str, ...] = ("msrvtt_orig", "videoufo_100k", "videoufo_full")
FIXED_KS: tuple[int, ...] = (1, 3, 5, 7)


def verify_p5_conf8_eligibility(runtime_root: Path, out_path: Path | None = None) -> dict[str, Any]:
    rt = Path(runtime_root)
    per_db: dict[str, Any] = {}
    all_eligible = True

    for db in P5_DATABASES:
        a3_ms_p = rt / "runs" / f"p5__{db}__a3_joint_qfes_adaptive" / "METRICS_SPLITS.json"
        a3_has_test2690 = False
        a3_test2690_cider = None
        if a3_ms_p.is_file():
            d = load_json(a3_ms_p)
            sp = (d.get("splits") or {}).get("test2690", {})
            if sp.get("CIDEr_x100") is not None:
                a3_has_test2690 = True
                a3_test2690_cider = float(sp["CIDEr_x100"])

        fixed_k_dev300: dict[str, float] = {}
        missing_fixed_dev300: list[str] = []
        for k in FIXED_KS:
            cand_tid = f"p0__{db}__original__k{k}"
            ms_p = rt / "runs" / cand_tid / "METRICS_SPLITS.json"
            if ms_p.is_file():
                d = load_json(ms_p)
                sp_dev = (d.get("splits") or {}).get("dev300", {})
                if sp_dev.get("CIDEr_x100") is not None:
                    fixed_k_dev300[f"k{k}"] = float(sp_dev["CIDEr_x100"])
                    continue
            missing_fixed_dev300.append(cand_tid)

        selected_best_k = (
            max(fixed_k_dev300.items(), key=lambda kv: kv[1])[0]
            if (len(missing_fixed_dev300) == 0 and fixed_k_dev300)
            else None
        )
        db_eligible = a3_has_test2690 and (len(missing_fixed_dev300) == 0)
        if not db_eligible:
            all_eligible = False

        per_db[db] = {
            "conf8_eligible": db_eligible,
            "a3_test2690_ready": a3_has_test2690,
            "a3_test2690_cider_x100": a3_test2690_cider,
            "dev300_fixed_k_cider_x100": fixed_k_dev300,
            "missing_dev300_fixed_k_runs": missing_fixed_dev300,
            "dev300_selected_strongest_fixed_k": selected_best_k,
            "selected_strictly_on_dev300": True,
        }

    result = {
        "schema": "uarcap_v3.p5_conf8_eligibility.v1",
        "generated_utc": utc_now_iso(),
        "conf8_all_databases_eligible": all_eligible,
        "status": "CONF8_ELIGIBLE_DEV300_VERIFIED" if all_eligible else "CONF8_BLOCKED_MISSING_REQUIRED_ASSETS",
        "databases": per_db,
    }
    if out_path is not None:
        atomic_write_json(out_path, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify P5 CONF8 same-condition dev300 fixed-k eligibility.")
    ap.add_argument("--runtime-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    res = verify_p5_conf8_eligibility(args.runtime_root, out_path=args.out)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["conf8_all_databases_eligible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
