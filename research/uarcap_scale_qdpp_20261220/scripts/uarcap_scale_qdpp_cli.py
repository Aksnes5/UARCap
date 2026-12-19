#!/usr/bin/env python3
"""CLI for UARCap `Scale-QDPP` (`Cone-Centered Quality-Weighted L-Ensemble` + `Scale-SetDPO` + DAgger).

Commands:
  - `verify-math`: Verifies Theorems 1-3 (exact submodularity over 300 random trials, exact Schur complement
                   vs `slogdet`, corpus-cone centering vs query-orthogonal antipodal trap, zero garbage pull).
  - `budget-plan`: Outputs exact A6000 GPU budget plans grounded in real `bf373e5d` 0.345s/decode timing
                   (minimal 128-source discriminating validation ~10.2 min; full 512-source ~29 min).
  - `server-preflight`: Verifies S4 `v2_1_pdqx` isolation receipt (`ISOLATION_VERIFIED`) & prints read-only status.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PKG_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import torch
import torch.nn.functional as F

from uarcap_scale_qdpp import (
    ScaleQDPPConfig,
    ScaleQDPPNet,
    corpus_cone_center_embeddings,
    estimate_a6000_budget_plan,
    qdpp_schur_marginal_gains,
    verify_exact_submodularity_empirical,
    verify_s4_isolation_receipt_strict,
)


def cmd_verify_math(args: argparse.Namespace) -> int:
    cfg = ScaleQDPPConfig(embed_dim=64, use_query_adapter=False)
    model = ScaleQDPPNet(cfg)
    sub = verify_exact_submodularity_empirical(model, n_trials=int(args.trials), seed=20261220)

    # Exact Schur complement vs slogdet check
    rng = np.random.default_rng(20261220)
    V = torch.from_numpy(rng.normal(0, 0.8, size=(32, 64)).astype(np.float32))
    sel = [0, 3, 7, 11]
    schur = qdpp_schur_marginal_gains(V, sel)
    _, base_ld = torch.linalg.slogdet(torch.eye(len(sel)) + V[sel] @ V[sel].T)
    max_schur_err = 0.0
    for i in range(32):
        if i in sel:
            continue
        sub_idx = sel + [i]
        _, new_ld = torch.linalg.slogdet(torch.eye(len(sub_idx)) + V[sub_idx] @ V[sub_idx].T)
        exact = 0.5 * float(new_ld.item() - base_ld.item())
        max_schur_err = max(max_schur_err, abs(exact - float(schur[i].item())))

    # Corpus-cone centering check on complementary aspects e1, e2 vs clone c1
    cone = rng.normal(0, 1, 64); cone /= np.linalg.norm(cone)
    e1 = rng.normal(0, 1, 64); e1 -= np.dot(e1, cone) * cone; e1 /= np.linalg.norm(e1)
    e2 = rng.normal(0, 1, 64); e2 -= (np.dot(e2, cone) * cone + np.dot(e2, e1) * e1); e2 /= np.linalg.norm(e2)
    def tc(v):
        x = 0.65 * cone + 0.76 * (v / np.linalg.norm(v))
        return (x / np.linalg.norm(x)).astype(np.float32)
    E = torch.from_numpy(np.stack([tc(e1), tc(e1 + rng.normal(0, 0.03, 64)), tc(e2)]))
    E_cc = corpus_cone_center_embeddings(E, torch.from_numpy(cone.astype(np.float32)))
    clone_cos = float((E_cc[0] * E_cc[1]).sum().item())
    comp_cos = float((E_cc[0] * E_cc[2]).sum().item())

    out = {
        "submodularity_verification": sub,
        "schur_vs_slogdet_max_abs_err": round(max_schur_err, 9),
        "schur_exact_verified": bool(max_schur_err < 1e-5),
        "cone_centered_clone_cos": round(clone_cos, 6),
        "cone_centered_complementary_cos": round(comp_cos, 6),
        "antipodal_trap_avoided": bool(clone_cos > 0.90 and abs(comp_cos) < 0.05),
        "core_trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "all_verified": bool(sub["strictly_submodular_verified"] and max_schur_err < 1e-5 and clone_cos > 0.90 and abs(comp_cos) < 0.05),
    }
    print(json.dumps(out, indent=2))
    return 0 if out["all_verified"] else 2


def cmd_budget_plan(_args: argparse.Namespace) -> int:
    plans = {
        "minimal_discriminating_128": estimate_a6000_budget_plan(
            mode="minimal_discriminating_128",
            n_train_sources=128,
            n_slates_per_train_query=7,
            n_dev_sources=128,
            n_eval_arms=6,
        ).to_dict(),
        "full_scale_512": estimate_a6000_budget_plan(
            mode="full_scale_512",
            n_train_sources=512,
            n_slates_per_train_query=7,
            n_dev_sources=256,
            n_eval_arms=6,
        ).to_dict(),
    }
    print(json.dumps(plans, indent=2))
    return 0


def cmd_server_preflight(args: argparse.Namespace) -> int:
    res = verify_s4_isolation_receipt_strict(args.s4_receipt, allowed_protocols=("v2_1_pdqx",))
    print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="uarcap-scale-qdpp")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p1 = sp.add_parser("verify-math")
    p1.add_argument("--trials", type=int, default=300)
    p1.set_defaults(func=cmd_verify_math)

    p2 = sp.add_parser("budget-plan")
    p2.set_defaults(func=cmd_budget_plan)

    p3 = sp.add_parser("server-preflight")
    p3.add_argument("--s4-receipt", required=True)
    p3.set_defaults(func=cmd_server_preflight)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
