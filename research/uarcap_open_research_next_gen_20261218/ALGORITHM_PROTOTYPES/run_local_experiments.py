"""Executable local experiment suite for UARCap next-generation open research.

Runs four strictly documented local experiments on Windows CPU:
  Exp 1 — Controlled Multi-Scale Datastore Scaling Benchmark (1K -> 5K -> 20K across 3 seeds):
          Compares Orig-TopK, Lexical-MMR, Static-Hubness, REPLUG-NLL, V4.2-ECPL,
          SC-VRSS (Candidate #1), VC-DPP (Candidate #3), and SC-VRSS + VV-ABG (Candidate #2).
  Exp 2 — Gradient SNR & Sample-Efficiency Stress Test:
          Smooth U_IDF distillation vs. V4.2 Antithetic PL-REINFORCE vs. Plain PL-REINFORCE
          across beam zero-inflation regimes (0%, 50%, 75.8%).
  Exp 3 — Surrogate Misalignment Stress Test:
          Corrupts U_IDF with additive exposure-bias noise (sigma = 0.0 -> 0.8) to measure the
          exact failure threshold where smooth surrogate distillation breaks down.
  Exp 4 — Analytical Single-RTX-A6000 (48 GiB) Resource & Latency Model + CPU Timing.
  Exp 5 — Strictly Compliant Offline Replay on Real MSR-VTT Train U0 Action Logs
          (`video1..video6512`, 3,972 sources; ZERO test2690/test2990 contact).

HONESTY DISCLAIMER:
  Experiments 1-3 are controlled synthetic mechanism studies; Experiment 4 is an analytical
  A6000 projection; Experiment 5 is offline compliant training-split action replay. NONE of
  these results are claimed as real GPU captioning CIDEr on MSR-VTT test2690 or VideoUFO FULL.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from a6000_resource_model import estimate_all_methods
from baselines import (
    REPLUGPointwiseNLLRetriever,
    V42ECPLRetriever,
    retrieve_lexical_mmr,
    retrieve_orig_topk,
    retrieve_static_hubness_debiased,
)
from objectives import (
    plackett_luce_logprob_and_grad,
    plackett_luce_sample,
    risk_averse_listwise_kl_loss_and_grad,
    v42_antithetic_involution_estimator,
)
from sc_vrss import SCVRSSModel, precompute_corpus_scale_stats
from simulator import MultiScaleCaptionWorld, SimulatorConfig
from u0_compliant_replay import run_u0_compliant_replay
from vc_dpp import VisualConditionedDPP
from vv_abg import VisualVerifiedAttentionBiasGate


def run_exp1_multiscale_benchmark(seeds: List[int] = [20261218, 20261219, 20261220]) -> Dict[str, object]:
    """Experiment 1: Controlled nested datastore scaling 1K -> 5K -> 20K across multiple seeds."""
    scales = [("small_1k", 1000), ("med_5k", 5000), ("large_20k", 20000)]
    method_names = [
        "Orig-TopK",
        "Lexical-MMR",
        "Static-Hubness",
        "REPLUG-NLL",
        "V4.2-ECPL",
        "SC-VRSS (Cand #1)",
        "VC-DPP (Cand #3)",
        "SC-VRSS+VV-ABG (Cand #2)",
    ]
    per_seed_results = []
    agg: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        m: {s[0]: {"cider_beam": [], "aspect_coverage": [], "noise_load": [], "redundancy_frac": []} for s in scales}
        for m in method_names
    }
    train_meta_per_seed = []

    for seed in seeds:
        cfg = SimulatorConfig(
            dim=32,
            n_patches=16,
            n_aspects=4,
            n_train_sources=60,
            n_val_sources=20,
            n_test_sources=50,
            videos_per_source=2,
            seed=seed,
        )
        world = MultiScaleCaptionWorld(cfg)
        chain = world.build_nested_datastore_chain(scales=scales, seed_offset=101)
        train_q = world.queries["train"]
        test_q = world.queries["test"]

        # Reference query bank strictly from train queries (zero val/test leak!)
        ref_q_bank = np.vstack([q.q_global for q in train_q])
        stats_by_scale = {
            name: precompute_corpus_scale_stats(ds.embeddings, ref_q_bank, k_hub=10, k_dens=8, dens_sample_size=512, seed=seed)
            for name, ds in chain.items()
        }

        # Train all learned methods strictly on train_q using med_5k (and small_1k->med_5k nested for V4.2),
        # then evaluate zero-shot extrapolation to large_20k AND protection on small_1k!
        ds_small = chain["small_1k"]
        ds_med = chain["med_5k"]
        stats_med = stats_by_scale["med_5k"]

        t0 = time.perf_counter()
        replug = REPLUGPointwiseNLLRetriever(dim=cfg.dim, rank=4, seed=seed + 1)
        replug.fit(world, train_q, ds_med, stats_med, pool_size=40, epochs=6, lr=0.05, seed=seed + 1)
        t_replug = time.perf_counter() - t0

        t0 = time.perf_counter()
        v42 = V42ECPLRetriever(dim=cfg.dim, rank=4, seed=seed + 2)
        v42_log = v42.fit_expansion_competition(
            world, train_q, ds_small=ds_small, ds_large=ds_med, pool_size=48, k=cfg.k_select, epochs=6, lr=0.03, seed=seed + 2
        )
        t_v42 = time.perf_counter() - t0

        t0 = time.perf_counter()
        sc_vrss = SCVRSSModel(dim=cfg.dim, n_heads=4, seed=seed + 3)
        sc_vrss.fit(world, train_q, ds_med, stats_med, pool_size=48, k=cfg.k_select, epochs=6, lr=0.08, neg_penalty=2.2, seed=seed + 3)
        t_sc = time.perf_counter() - t0

        t0 = time.perf_counter()
        vc_dpp = VisualConditionedDPP(dim=cfg.dim, n_heads=4, seed=seed + 4)
        vc_dpp.fit(world, train_q, ds_med, stats_med, pool_size=48, k=cfg.k_select, epochs=8, lr=0.05, seed=seed + 4)
        t_dpp = time.perf_counter() - t0

        # Train VV-ABG on multi-scale retrieved sets (small_1k + med_5k) from SC-VRSS (strictly train_q!)
        t0 = time.perf_counter()
        vv_abg = VisualVerifiedAttentionBiasGate()
        train_sets_med = [sc_vrss.retrieve(q, ds_med, stats_med, world, pool_size=48, k=cfg.k_select) for q in train_q]
        vv_abg.fit(world, train_q, ds_med, stats_med, train_sets_med, epochs=25, lr=0.06, seed=seed + 5)
        t_vv = time.perf_counter() - t0

        train_meta_per_seed.append(
            {
                "seed": seed,
                "cpu_fit_sec": {
                    "REPLUG-NLL": round(t_replug, 3),
                    "V4.2-ECPL": round(t_v42, 3),
                    "SC-VRSS": round(t_sc, 3),
                    "VC-DPP": round(t_dpp, 3),
                    "VV-ABG": round(t_vv, 3),
                },
                "v42_beam_generations": v42_log["n_beam_generations"],
                "v42_nonzero_diff_rate": round(float(v42_log["nonzero_diff_rate"]), 4),
                "sc_vrss_learned_theta": [round(float(x), 4) for x in sc_vrss.stage2.theta],
                "vv_abg_alpha_gate": round(float(vv_abg.alpha_gate), 4),
            }
        )

        # Evaluate ALL 8 methods on held-out source-isolated test_q across small_1k -> med_5k -> large_20k!
        seed_table: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in method_names}
        for s_name, _sz in scales:
            ds = chain[s_name]
            st = stats_by_scale[s_name]
            for m in method_names:
                ciders, covs, noises, reds = [], [], [], []
                for q in test_q:
                    gate = None
                    if m == "Orig-TopK":
                        sel = retrieve_orig_topk(q, ds, world, k=cfg.k_select)
                    elif m == "Lexical-MMR":
                        sel = retrieve_lexical_mmr(q, ds, world, k=cfg.k_select)
                    elif m == "Static-Hubness":
                        sel = retrieve_static_hubness_debiased(q, ds, st, world, k=cfg.k_select)
                    elif m == "REPLUG-NLL":
                        sel = replug.retrieve(q, ds, st, world, k=cfg.k_select)
                    elif m == "V4.2-ECPL":
                        sel = v42.retrieve(q, ds, world, k=cfg.k_select)
                    elif m == "SC-VRSS (Cand #1)":
                        sel = sc_vrss.retrieve(q, ds, st, world, pool_size=48, k=cfg.k_select)
                    elif m == "VC-DPP (Cand #3)":
                        sel = vc_dpp.retrieve(q, ds, st, world, pool_size=48, k=cfg.k_select)
                    elif m == "SC-VRSS+VV-ABG (Cand #2)":
                        sel = sc_vrss.retrieve(q, ds, st, world, pool_size=48, k=cfg.k_select)
                        gate = vv_abg.predict_gate_survival(q, ds, sel, st)
                    else:
                        raise ValueError(m)
                    ev = world.evaluate_evidence_set(q, ds, sel, gate_attenuation=gate)
                    ciders.append(ev["cider_beam"])
                    covs.append(ev["aspect_coverage"])
                    noises.append(ev["noise_load"])
                    reds.append(ev["redundancy_frac"])
                seed_table[m][s_name] = {
                    "cider_beam": float(np.mean(ciders)),
                    "aspect_coverage": float(np.mean(covs)),
                    "noise_load": float(np.mean(noises)),
                    "redundancy_frac": float(np.mean(reds)),
                }
                agg[m][s_name]["cider_beam"].append(float(np.mean(ciders)))
                agg[m][s_name]["aspect_coverage"].append(float(np.mean(covs)))
                agg[m][s_name]["noise_load"].append(float(np.mean(noises)))
                agg[m][s_name]["redundancy_frac"].append(float(np.mean(reds)))
        per_seed_results.append({"seed": seed, "table": seed_table})

    summary = {}
    for m in method_names:
        summary[m] = {}
        for s_name, _ in scales:
            summary[m][s_name] = {
                k: round(float(np.mean(v)), 4) for k, v in agg[m][s_name].items()
            }
            summary[m][s_name]["cider_beam_std"] = round(float(np.std(agg[m][s_name]["cider_beam"])), 4)
        # Compute scaling gain T = large_20k - small_1k and monotonic flag
        c_s = summary[m]["small_1k"]["cider_beam"]
        c_m = summary[m]["med_5k"]["cider_beam"]
        c_l = summary[m]["large_20k"]["cider_beam"]
        summary[m]["scaling_delta_large_minus_small"] = round(c_l - c_s, 4)
        summary[m]["monotonic_non_decreasing"] = bool(c_m >= c_s - 0.05 and c_l >= c_m - 0.05)

    return {
        "n_seeds": len(seeds),
        "scales": [s[0] for s in scales],
        "summary_mean_over_seeds": summary,
        "train_meta_per_seed": train_meta_per_seed,
    }


def run_exp2_gradient_snr(seed: int = 2026) -> Dict[str, object]:
    """Experiment 2: Gradient cosine alignment & SNR under 0%, 50%, 75.8% discrete beam zero-inflation."""
    rng = np.random.default_rng(seed)
    m = 32
    k = 5
    tau = 0.25
    # Ground-truth latent utilities & initial noisy scores
    true_u = rng.normal(0.0, 1.0, size=m)
    scores = 0.4 * true_u + rng.normal(0.0, 0.8, size=m)
    # Exact target gradient direction for maximizing expected latent utility (reference truth via 4000 MC)
    mc_grads = []
    for _ in range(4000):
        pi = plackett_luce_sample(scores, k=k, tau=tau, rng=rng)
        r = float(np.sum(true_u[pi]))
        _, g = plackett_luce_logprob_and_grad(scores, pi, tau=tau)
        mc_grads.append(r * g)
    true_grad = np.mean(mc_grads, axis=0)
    true_grad_norm = float(np.linalg.norm(true_grad))

    out = {}
    for zero_rate in (0.0, 0.50, 0.758):
        n_trials = 300
        plain_grads = []
        v42_grads = []
        # Deterministic involution: swap item 0 <-> item 1 when exactly one appears
        for _ in range(n_trials):
            pi = plackett_luce_sample(scores, k=k, tau=tau, rng=rng)
            pi_sw = pi.copy()
            in0 = np.where(pi == 0)[0]
            in1 = np.where(pi == 1)[0]
            if len(in0) > 0 and len(in1) == 0:
                pi_sw[in0[0]] = 1
            elif len(in1) > 0 and len(in0) == 0:
                pi_sw[in1[0]] = 0

            # Discrete beam reward with zero-inflation deadzone + heavy-tail jitter
            def _beam_r(perm: np.ndarray) -> float:
                raw = float(np.sum(true_u[perm]))
                if rng.random() < zero_rate:
                    return 0.0
                return raw + float(rng.normal(0.0, 0.8))

            r_a = _beam_r(pi)
            r_b = r_a if np.array_equal(pi, pi_sw) else _beam_r(pi_sw)
            _, g_a = plackett_luce_logprob_and_grad(scores, pi, tau=tau)
            plain_grads.append(r_a * g_a)
            g_v42, _ = v42_antithetic_involution_estimator(scores, pi, pi_sw, r_a, r_b, tau=tau)
            v42_grads.append(g_v42)

        # Smooth U_IDF listwise KL gradient (deterministic per video, optional tiny ref sampling noise)
        uidf_grads = []
        for _ in range(n_trials):
            noisy_u = true_u + rng.normal(0.0, 0.12, size=m)
            _, g_kl = risk_averse_listwise_kl_loss_and_grad(scores, noisy_u, tau_score=tau, beta_util=0.5, neg_penalty=1.5)
            uidf_grads.append(-g_kl)  # ascent direction

        def _metrics(G_list: List[np.ndarray]) -> Dict[str, float]:
            G = np.vstack(G_list)
            mean_g = G.mean(axis=0)
            var_trace = float(np.mean(np.sum((G - mean_g) ** 2, axis=1)))
            sig_sq = float(np.sum(mean_g ** 2))
            snr = sig_sq / max(var_trace, 1e-12)
            cos_align = float(np.dot(mean_g, true_grad) / max(np.linalg.norm(mean_g) * true_grad_norm, 1e-12))
            per_sample_cos = [
                float(np.dot(g, true_grad) / max(np.linalg.norm(g) * true_grad_norm, 1e-12))
                for g in G
            ]
            return {
                "gradient_snr": round(snr, 4),
                "mean_cosine_to_true_grad": round(cos_align, 4),
                "per_sample_cosine_mean": round(float(np.mean(per_sample_cos)), 4),
                "variance_trace": round(var_trace, 4),
            }

        out[f"zero_inflation_{int(round(zero_rate * 1000)) / 10:.1f}pct"] = {
            "Plain_PL_REINFORCE": _metrics(plain_grads),
            "V4.2_Antithetic_PL": _metrics(v42_grads),
            "Smooth_U_IDF_Distill": _metrics(uidf_grads),
        }
    return out


def run_exp3_surrogate_misalignment_stress(seed: int = 20261218) -> Dict[str, object]:
    """Experiment 3: Failure boundary test — deliberately inject exposure-bias noise into U_IDF."""
    cfg = SimulatorConfig(
        dim=32, n_patches=16, n_aspects=4, n_train_sources=50, n_val_sources=15, n_test_sources=40, videos_per_source=2, seed=seed
    )
    world = MultiScaleCaptionWorld(cfg)
    chain = world.build_nested_datastore_chain(scales=[("small_1k", 1000), ("large_20k", 20000)], seed_offset=202)
    train_q = world.queries["train"]
    test_q = world.queries["test"]
    ref_q = np.vstack([q.q_global for q in train_q])
    ds_large = chain["large_20k"]
    st_large = precompute_corpus_scale_stats(ds_large.embeddings, ref_q, k_hub=10, k_dens=8, dens_sample_size=512, seed=seed)

    orig_cider = float(np.mean([world.evaluate_evidence_set(q, ds_large, retrieve_orig_topk(q, ds_large, world, k=5))["cider_beam"] for q in test_q]))

    stress = {"Orig-TopK_large_20k_cider": round(orig_cider, 4), "noise_levels": {}}
    for sigma in (0.0, 0.15, 0.35, 0.70, 1.50):
        # Measure actual Spearman correlation between corrupted U_IDF and true cider_continuous on train pool
        corrs = []
        rng = np.random.default_rng(seed + int(sigma * 100))
        for q in train_q[:25]:
            cands = retrieve_orig_topk(q, ds_large, world, k=20, prefilter_m=128)
            u_noisy, c_true = [], []
            for c in cands:
                ev = world.evaluate_evidence_set(q, ds_large, [int(c)])
                u_noisy.append(ev["u_idf"] + float(rng.normal(0.0, sigma)))
                c_true.append(ev["cider_continuous"])
            if np.std(u_noisy) > 1e-9 and np.std(c_true) > 1e-9:
                rx = np.argsort(np.argsort(u_noisy)).astype(np.float64)
                ry = np.argsort(np.argsort(c_true)).astype(np.float64)
                corrs.append(float(np.corrcoef(rx, ry)[0, 1]))

        model = SCVRSSModel(dim=cfg.dim, n_heads=4, seed=seed)
        model.fit(
            world,
            train_q,
            ds_large,
            st_large,
            pool_size=48,
            k=5,
            epochs=5,
            lr=0.08,
            surrogate_noise_std=sigma,
            seed=seed,
        )
        test_cider = float(
            np.mean([world.evaluate_evidence_set(q, ds_large, model.retrieve(q, ds_large, st_large, world, pool_size=48, k=5))["cider_beam"] for q in test_q])
        )
        stress["noise_levels"][f"sigma_{sigma:.2f}"] = {
            "mean_surrogate_cider_spearman": round(float(np.mean(corrs)), 4),
            "sc_vrss_large_20k_cider": round(test_cider, 4),
            "delta_vs_orig": round(test_cider - orig_cider, 4),
        }
    return stress


def main() -> None:
    repo_root = THIS_DIR.parents[2]
    print("Running Exp 1: Controlled Multi-Scale Datastore Scaling Benchmark (3 seeds)...")
    exp1 = run_exp1_multiscale_benchmark()
    print("Running Exp 2: Gradient SNR & Zero-Inflation Stress Test...")
    exp2 = run_exp2_gradient_snr()
    print("Running Exp 3: Surrogate Misalignment Failure-Boundary Test...")
    exp3 = run_exp3_surrogate_misalignment_stress()
    print("Running Exp 4: Analytical Single-A6000 (48 GiB) Resource & Latency Model...")
    exp4 = estimate_all_methods(n_train_sources=1000, videos_per_source=2, epochs=3)
    print("Running Exp 5: Strictly Compliant Real U0 Train-Split Offline Replay...")
    exp5 = run_u0_compliant_replay(repo_root=repo_root)

    payload = {
        "disclaimer": (
            "Experiments 1-3 are controlled synthetic mechanism benchmarks; Experiment 4 is an "
            "analytical A6000 projection calibrated to verified server primitives; Experiment 5 is "
            "strictly compliant offline MSR-VTT training-split replay (video1..6512, zero test contact). "
            "NONE of these results represent real GPU captioning CIDEr on MSR-VTT test2690 or VideoUFO FULL."
        ),
        "exp1_multiscale_benchmark": exp1,
        "exp2_gradient_snr": exp2,
        "exp3_surrogate_misalignment": exp3,
        "exp4_a6000_resource_model": exp4,
        "exp5_u0_compliant_replay": exp5,
    }
    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "local_experiment_outputs.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved complete results to {out_path}")

    # Concise stdout summary table
    print("\n=== EXP 1 SUMMARY (Controlled Synthetic Scaling, 3-Seed Mean CIDEr) ===")
    for m, d in exp1["summary_mean_over_seeds"].items():
        print(
            f"{m:26s} | 1K={d['small_1k']['cider_beam']:6.2f} | 5K={d['med_5k']['cider_beam']:6.2f} "
            f"| 20K={d['large_20k']['cider_beam']:6.2f} | d(20K-1K)={d['scaling_delta_large_minus_small']:+6.2f} "
            f"| mono={d['monotonic_non_decreasing']}"
        )


if __name__ == "__main__":
    main()
