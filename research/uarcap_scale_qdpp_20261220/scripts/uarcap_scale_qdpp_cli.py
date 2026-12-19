#!/usr/bin/env python3
"""Production CLI for UARCap `Scale-QDPP` (`Cone-Centered Quality-Weighted L-Ensemble` + Direct Real-Decode Learning).

Subcommands:
  - `verify-math`: Verifies exact separation of monotone submodular gain `G_theta` vs non-monotone submodular
                   `J_theta = G - C`, exact Schur complement vs `slogdet`, corpus-cone centering vs query-
                   orthogonal antipodal trap, and 1:1 protocol/arm/budget parity!
  - `budget-plan`: Outputs exact end-to-end A6000 budget plans for Stage Q1 (128-src, 9 arms) and Stage Q2
                   (512-src, 4 nested scales x 8 arms) including retrieval, pools, OOF, DAgger, eval & margin.
  - `audit-proxy-statistics`: Outputs rigorous bootstrap 95% CIs, Wilcoxon/sign p-values, and cross-source
                              heterogeneity analysis of `bf373e5d` real `U-IDF` / `U-SMI` / `U-VBF` runs.
  - `create-auth-template`: Generates an unsigned authorization template JSON strictly matching Stage Q1 / Q2
                            budget bounds (requires explicit operator authorization before GPU execution!).
  - `server-preflight`: Zero-GPU read-only preflight verifying ALL server assets + full cryptographic S4
                        `v2_1_pdqx` receipt seal & `full_closure_sha256` + `E_videoufo` row mapping!
  - `run-stage-q1`: Zero-callback production Stage Q1 (real EVCap + Vicuna-7B + official Java PTB + 7-axis cache
                    + S4 nested chain + 5-fold OOF objective/adapter check + DAgger + 9-arm dev128 shootout).
  - `run-stage-q2`: Zero-callback production Stage Q2 (512-source training + strict nested 10k -> 100k -> 500k
                    -> full_isolated scaling curve evaluation on dev256 with paired bootstrap CIs!).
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

from uarcap_scale_qdpp import (
    DEFAULT_STAGE_Q1_EVAL_ARMS,
    DEFAULT_STAGE_Q2_PER_SCALE_ARMS,
    STAGE_Q2_NESTED_SCALES,
    ScaleQDPPConfig,
    ScaleQDPPNet,
    corpus_cone_center_embeddings,
    estimate_a6000_budget_plan,
    load_frozen_protocol_config,
    qdpp_schur_marginal_gains,
    run_bf373e5d_rigorous_proxy_re_audit,
    run_stage_q1_production,
    run_stage_q2_production,
    verify_exact_submodularity_empirical,
    verify_s4_full_seal_and_build_nested_chain,
    verify_s4_isolation_receipt_strict,
)
from uarcap_scale_qdpp.server_runner import _atomic_write_json, _ensure_shared_server_packages_on_path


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

    def tc(v: np.ndarray) -> np.ndarray:
        x = 0.65 * cone + 0.76 * (v / np.linalg.norm(v))
        return (x / np.linalg.norm(x)).astype(np.float32)

    E = torch.from_numpy(np.stack([tc(e1), tc(e1 + rng.normal(0, 0.03, 64)), tc(e2)]))
    E_cc = corpus_cone_center_embeddings(E, torch.from_numpy(cone.astype(np.float32)))
    clone_cos = float((E_cc[0] * E_cc[1]).sum().item())
    comp_cos = float((E_cc[0] * E_cc[2]).sum().item())

    # Protocol 1:1 arm & budget parity verification (Item 2!)
    proto = load_frozen_protocol_config()
    q1_plan = estimate_a6000_budget_plan(
        mode="stage_q1_minimal_discriminating_128",
        n_train_sources=128, n_slates_per_train_query=8, n_dagger_trained_models=3,
        n_dev_sources=128, n_eval_scales=1, eval_arms=DEFAULT_STAGE_Q1_EVAL_ARMS,
    )
    q2_plan = estimate_a6000_budget_plan(
        mode="stage_q2_full_multiscale_512",
        n_train_sources=512, n_slates_per_train_query=8, n_dagger_trained_models=3,
        n_dev_sources=256, n_eval_scales=len(STAGE_Q2_NESTED_SCALES), eval_arms=DEFAULT_STAGE_Q2_PER_SCALE_ARMS,
    )
    proto_arm_parity = (
        list(proto["default_stage_q1_eval_arms"]) == list(DEFAULT_STAGE_Q1_EVAL_ARMS)
        and list(proto["default_stage_q2_per_scale_eval_arms"]) == list(DEFAULT_STAGE_Q2_PER_SCALE_ARMS)
        and int(proto["honest_a6000_budget_authorization"]["stage_q1_minimal_discriminating_128"]["n_eval_arms"]) == q1_plan.n_eval_arms
        and int(proto["honest_a6000_budget_authorization"]["stage_q2_full_multiscale_512"]["n_per_scale_eval_arms"]) == q2_plan.n_eval_arms
    )

    out = {
        "submodularity_and_monotonicity_audit": sub,
        "schur_vs_slogdet_max_abs_err": round(max_schur_err, 9),
        "schur_exact_verified": bool(max_schur_err < 1e-5),
        "cone_centered_clone_cos": round(clone_cos, 6),
        "cone_centered_complementary_cos": round(comp_cos, 6),
        "antipodal_trap_avoided": bool(clone_cos > 0.90 and abs(comp_cos) < 0.05),
        "core_trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "protocol_arm_and_budget_1to1_parity": proto_arm_parity,
        "all_verified": bool(
            sub["strictly_submodular_verified"]
            and sub["G_monotone_submodular_verified"]
            and (not sub["J_is_monotone"])
            and max_schur_err < 1e-5
            and clone_cos > 0.90
            and abs(comp_cos) < 0.05
            and proto_arm_parity
        ),
    }
    print(json.dumps(out, indent=2))
    return 0 if out["all_verified"] else 2


def cmd_budget_plan(_args: argparse.Namespace) -> int:
    plans = {
        "stage_q1_minimal_discriminating_128": estimate_a6000_budget_plan(
            mode="stage_q1_minimal_discriminating_128",
            n_train_sources=128,
            n_slates_per_train_query=8,
            n_dagger_trained_models=3,
            oof_eval_mode="cached_slate_rerank",
            n_dev_sources=128,
            n_eval_scales=1,
            eval_arms=DEFAULT_STAGE_Q1_EVAL_ARMS,
        ).to_dict(),
        "stage_q2_full_multiscale_512": estimate_a6000_budget_plan(
            mode="stage_q2_full_multiscale_512",
            n_train_sources=512,
            n_slates_per_train_query=8,
            n_dagger_trained_models=3,
            oof_eval_mode="cached_slate_rerank",
            n_dev_sources=256,
            n_eval_scales=len(STAGE_Q2_NESTED_SCALES),
            eval_arms=DEFAULT_STAGE_Q2_PER_SCALE_ARMS,
        ).to_dict(),
    }
    print(json.dumps(plans, indent=2))
    return 0


def cmd_audit_proxy_statistics(_args: argparse.Namespace) -> int:
    report = run_bf373e5d_rigorous_proxy_re_audit(seed=20261220)
    print(json.dumps(report, indent=2))
    return 0


def cmd_create_auth_template(args: argparse.Namespace) -> int:
    _ensure_shared_server_packages_on_path()
    from uarcap_next_gen.gpu_ledger import create_gate_authorization_payload

    stage = str(args.stage)
    if stage == "stage_q1":
        plan = estimate_a6000_budget_plan(
            mode="stage_q1_minimal_discriminating_128",
            n_train_sources=128, n_slates_per_train_query=8, n_dagger_trained_models=3,
            n_dev_sources=128, n_eval_scales=1, eval_arms=DEFAULT_STAGE_Q1_EVAL_ARMS,
        )
        gate = "scale_qdpp_stage_q1"
    elif stage == "stage_q2":
        plan = estimate_a6000_budget_plan(
            mode="stage_q2_full_multiscale_512",
            n_train_sources=512, n_slates_per_train_query=8, n_dagger_trained_models=3,
            n_dev_sources=256, n_eval_scales=len(STAGE_Q2_NESTED_SCALES), eval_arms=DEFAULT_STAGE_Q2_PER_SCALE_ARMS,
        )
        gate = "scale_qdpp_stage_q2"
    else:
        raise ValueError(f"Unsupported stage={stage!r}")

    payload = create_gate_authorization_payload(
        authorized_gate=gate,
        issued_by=str(args.authorized_by),
        max_wall_seconds=float(plan.recommended_authorized_wall_minutes * 60.0),
        max_beam5_decodes=int(plan.authorized_max_beam5_decodes),
        max_u_idf_passes=0,
        max_backward_steps=0,
        max_llm_backward_steps=0,
        max_retriever_backward_steps=int(plan.max_retriever_backward_steps),
        max_vram_gib=float(plan.max_vram_gib),
        notes=f"Scale-QDPP {stage} independent authorization (strictly after S4 v2_1_pdqx and prior authorized V4.2/SC-VRR queue).",
    )
    if not bool(args.approve):
        payload["approved"] = False
    if args.output_json:
        _atomic_write_json(args.output_json, payload)
    print(json.dumps(payload, indent=2))
    return 0


def cmd_server_preflight(args: argparse.Namespace) -> int:
    seal = verify_s4_isolation_receipt_strict(
        args.s4_receipt,
        allowed_protocols=("v2_1_pdqx",),
        require_production_eligible=not bool(args.allow_non_production_s4),
    )
    out: dict[str, object] = {"s4_seal_verified": seal}
    if args.server_config:
        spec = json.loads(Path(args.server_config).read_text(encoding="utf-8"))
        feat = spec["features"]
        ev = spec["evcap"]
        checks = {
            "q_train_split1683": Path(feat["q_train_split1683_path"]).exists(),
            "I_train_split1683": Path(feat["I_train_split1683_path"]).exists(),
            "ids_train_split1683": Path(feat["ids_train_split1683_path"]).exists(),
            "E_videoufo": Path(feat["E_videoufo_path"]).exists(),
            "E_videoufo_ids": Path(feat.get("E_videoufo_ids_path") or feat.get("videoufo_brief_ids_path", "")).exists(),
            "videoufo_csv": Path(feat["videoufo_csv_path"]).exists(),
            "source_split_manifest": Path(feat["source_split_manifest_path"]).exists(),
            "references_json": Path(feat["references_json_path"]).exists(),
            "evcap_checkpoint": Path(ev["checkpoint_path"]).exists(),
            "vicuna_dir": Path(ev["vicuna_dir"]).exists(),
            "production_prompt_file": Path(ev["production_prompt_file_path"]).exists(),
            "scorer_dir": Path(ev["scorer_dir"]).exists(),
        }
        out["asset_existence_checks"] = checks
        out["all_static_assets_present"] = all(checks.values())
        if all(checks.values()) and args.verify_e_row_mapping:
            E_mmap = np.load(feat["E_videoufo_path"], mmap_mode="r")
            brief_p = feat.get("E_videoufo_ids_path") or feat.get("videoufo_brief_ids_path")
            chain = verify_s4_full_seal_and_build_nested_chain(
                receipt_path=args.s4_receipt,
                e_rows_total=int(E_mmap.shape[0]),
                videoufo_brief_ids_path=brief_p,
                require_production_eligible=not bool(args.allow_non_production_s4),
            )
            out["s4_nested_chain_summary"] = chain.summary_dict()
    print(json.dumps(out, indent=2))
    return 0


def cmd_run_stage_q1(args: argparse.Namespace) -> int:
    report = run_stage_q1_production(
        server_config_path=args.server_config,
        s4_receipt_path=args.s4_receipt,
        auth_token_file=args.auth_token_file,
        budget_ledger_path=args.budget_ledger,
        output_dir=args.output_dir,
        shared_beam5_cache_dir=args.shared_beam5_cache_dir,
        device=args.device,
        gpu_lock_path=args.gpu_lock_path,
        authorize_gpu=bool(args.authorize_gpu),
        n_train_sources=int(args.n_train_sources),
        n_dev_sources=int(args.n_dev_sources),
        small_anchor_tier=str(args.small_anchor_tier),
        target_large_tier=str(args.target_large_tier),
        oof_eval_mode=str(args.oof_eval_mode),
        epochs_round1=int(args.epochs_round1),
        epochs_dagger=int(args.epochs_dagger),
        chunk_size=int(args.chunk_size),
        seed=int(args.seed),
    )
    print(json.dumps({"verdict": report["verdict"], "best_learned_arm": report["best_learned_arm"], "arm_mean_cider_x100": report["dev_evaluation"]["arm_mean_cider_x100"]}, indent=2))
    return 0


def cmd_run_stage_q2(args: argparse.Namespace) -> int:
    scales = [s.strip() for s in str(args.eval_scales).split(",") if s.strip()]
    report = run_stage_q2_production(
        server_config_path=args.server_config,
        s4_receipt_path=args.s4_receipt,
        auth_token_file=args.auth_token_file,
        budget_ledger_path=args.budget_ledger,
        output_dir=args.output_dir,
        shared_beam5_cache_dir=args.shared_beam5_cache_dir,
        device=args.device,
        gpu_lock_path=args.gpu_lock_path,
        authorize_gpu=bool(args.authorize_gpu),
        n_train_sources=int(args.n_train_sources),
        n_dev_sources=int(args.n_dev_sources),
        small_anchor_tier=str(args.small_anchor_tier),
        eval_scales=scales,
        oof_eval_mode=str(args.oof_eval_mode),
        epochs_round1=int(args.epochs_round1),
        epochs_dagger=int(args.epochs_dagger),
        chunk_size=int(args.chunk_size),
        seed=int(args.seed),
    )
    print(json.dumps({"verdict": report["verdict"], "scale_qdpp_full_vs_small_raw_k5_ci": report["scale_qdpp_full_vs_small_raw_k5_ci"]}, indent=2))
    return 0


def _add_common_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--server-config", required=True)
    p.add_argument("--s4-receipt", required=True)
    p.add_argument("--auth-token-file", required=True)
    p.add_argument("--budget-ledger", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--shared-beam5-cache-dir", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu-lock-path", default=None)
    p.add_argument("--authorize-gpu", action="store_true")
    p.add_argument("--oof-eval-mode", choices=["cached_slate_rerank", "live_decode"], default="cached_slate_rerank")
    p.add_argument("--epochs-round1", type=int, default=24)
    p.add_argument("--epochs-dagger", type=int, default=16)
    p.add_argument("--chunk-size", type=int, default=65536)
    p.add_argument("--seed", type=int, default=20261220)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="uarcap-scale-qdpp")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p1 = sp.add_parser("verify-math")
    p1.add_argument("--trials", type=int, default=300)
    p1.set_defaults(func=cmd_verify_math)

    p2 = sp.add_parser("budget-plan")
    p2.set_defaults(func=cmd_budget_plan)

    p3 = sp.add_parser("audit-proxy-statistics")
    p3.set_defaults(func=cmd_audit_proxy_statistics)

    p4 = sp.add_parser("create-auth-template")
    p4.add_argument("--stage", choices=["stage_q1", "stage_q2"], required=True)
    p4.add_argument("--authorized-by", default="PENDING_OPERATOR_EXPLICIT_APPROVAL")
    p4.add_argument("--approve", action="store_true", help="Explicitly set approved=true (default false for safety template).")
    p4.add_argument("--output-json", default=None)
    p4.set_defaults(func=cmd_create_auth_template)

    p5 = sp.add_parser("server-preflight")
    p5.add_argument("--s4-receipt", required=True)
    p5.add_argument("--server-config", default=None)
    p5.add_argument("--verify-e-row-mapping", action="store_true")
    p5.add_argument("--allow-non-production-s4", action="store_true")
    p5.set_defaults(func=cmd_server_preflight)

    p6 = sp.add_parser("run-stage-q1")
    _add_common_run_args(p6)
    p6.add_argument("--n-train-sources", type=int, default=128)
    p6.add_argument("--n-dev-sources", type=int, default=128)
    p6.add_argument("--small-anchor-tier", default="100k")
    p6.add_argument("--target-large-tier", default="full_isolated")
    p6.set_defaults(func=cmd_run_stage_q1)

    p7 = sp.add_parser("run-stage-q2")
    _add_common_run_args(p7)
    p7.add_argument("--n-train-sources", type=int, default=512)
    p7.add_argument("--n-dev-sources", type=int, default=256)
    p7.add_argument("--small-anchor-tier", default="10k")
    p7.add_argument("--eval-scales", default="10k,100k,500k,full_isolated")
    p7.set_defaults(func=cmd_run_stage_q2)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
