"""Tests for stats (Holm-Bonferroni, corpus BLEU bootstrap, seed pooling, DiD), 18 diagnostics, figures, watchdog auto-stop, & delivery safety."""

from __future__ import annotations

from pathlib import Path

from uarcap_qfes.atomic_io import atomic_write_json, load_json
from uarcap_qfes.evidence_diagnostics import (
    compute_evidence_pack_diagnostics,
    compute_indomain_vs_outofdomain_style_comparison,
    compute_lexical_adoption_rate,
    compute_qfes_trace_diagnostics,
    compute_topk_overlap,
    compute_win_loss_tie_breakdown,
)
from uarcap_qfes.figures import generate_all_available_figures
from uarcap_qfes.milestone_delivery import (
    attempt_resilient_git_push,
    audit_delivery_directory_safety,
    generate_final_summary_markdown,
    package_milestone_delivery,
)
from uarcap_qfes.qfes_filter import apply_qfes_method_to_query, decompose_caption_rule_based
from uarcap_qfes.stats_analysis import (
    corpus_bleu_cluster_bootstrap,
    holm_bonferroni,
    paired_did_interaction,
    pool_random_seeds_per_query,
    run_unified_statistical_suite,
    source_clustered_bootstrap_paired,
)
from uarcap_qfes.watchdog import inspect_runtime_health


def test_statistical_suite_holm_corpus_bleu_seed_pooling_and_did() -> None:
    # Separated Holm-Bonferroni
    hb = holm_bonferroni({"h1": 0.005, "h2": 0.03, "h3": 0.20}, alpha=0.05)
    assert hb["h1"]["adjusted_p_holm"] == 0.015 and hb["h1"]["reject_at_alpha"] is True
    assert hb["h2"]["adjusted_p_holm"] == 0.06 and hb["h2"]["reject_at_alpha"] is False

    # Per-sample source-clustered bootstrap
    n = 40
    sa = {f"q{i}": 0.75 + 0.002 * (i % 5) for i in range(n)}
    sb = {f"q{i}": 0.68 + 0.002 * (i % 5) for i in range(n)}
    cl = {f"q{i}": f"vid_{i // 2}" for i in range(n)}
    boot = source_clustered_bootstrap_paired(sa, sb, cluster_by_query=cl, n_boot=1000, seed=42)
    assert boot["n_queries"] == 40 and boot["n_clusters"] == 20
    assert boot["mean_diff"] > 6.5 and boot["ci95_low"] > 0.0

    # Corpus-level cluster-resampled BLEU-1..4 (never per-sample averaged!)
    refs = {f"q{i}": ["a man plays an acoustic guitar on a stage"] for i in range(20)}
    ha = {f"q{i}": "a man plays an acoustic guitar on a stage" for i in range(20)}
    hb_txt = {f"q{i}": "a man holds something outdoors" for i in range(20)}
    bleu_res = corpus_bleu_cluster_bootstrap(ha, hb_txt, refs, n_boot=200, seed=42)
    assert bleu_res["never_per_sample_averaged"] is True
    assert bleu_res["metrics"]["Bleu_4"]["corpus_a_x100"] == 100.0
    assert bleu_res["metrics"]["Bleu_4"]["corpus_diff_x100"] > 50.0

    # F2-A + F2-B per-query pooling preserves N (never doubles to 2N)
    pooled, psum = pool_random_seeds_per_query({"q1": 0.70, "q2": 0.60}, {"q1": 0.72, "q2": 0.58})
    assert len(pooled) == 2 and psum["sample_size_inflated"] is False
    assert abs(pooled["q1"] - 0.71) < 1e-12

    # Direct paired DiD interaction
    sc = {f"q{i}": 0.70 for i in range(n)}
    sd = {f"q{i}": 0.70 for i in range(n)}
    did = paired_did_interaction(sa, sb, sc, sd, cluster_by_query=cl, n_boot=1000, seed=42)
    assert did["interaction_test_type"] == "DIRECT_PAIRED_DIFFERENCE_IN_DIFFERENCES"
    assert did["mean_diff"] > 6.5

    suite = run_unified_statistical_suite({"CONF_1": boot, "CONF_2": did}, {"EXP_A": {"p_two_sided": 0.04}})
    assert suite["confirmatory_family_size"] == 2 and suite["exploratory_family_size"] == 1
    assert "NOT factual correctness" in suite["non_factuality_disclaimer"]


def test_all_18_diagnostics_and_publication_figures(tmp_path: Path) -> None:
    ext_in = {
        "q1": [["a man plays guitar on stage", "a man plays acoustic guitar"], [0.8, 0.7], [["v1.0"], ["v2.0"]]],
        "q2": [["a woman cooks soup in kitchen", "a chef prepares dinner"], [0.75, 0.65], [["v3.0"], ["v4.0"]]],
    }
    ext_out = {
        "q1": [["a musician strums a wooden guitar on a bright concert stage wearing a hat", "a singer plays guitar"], [0.6, 0.5], [["u1.0"], ["u2.0"]]],
        "q2": [["a person chops fresh vegetables on a table inside a cozy restaurant", "someone prepares food"], [0.55, 0.5], [["u3.0"], ["u4.0"]]],
    }
    ov = compute_topk_overlap(ext_in, ext_out, k=2)
    pack = compute_evidence_pack_diagnostics(ext_out, k=2)
    assert ov["n_queries"] == 2 and pack["prompt_token_count_mean"] > 0 and pack["mean_unique_source_videos_per_query"] == 2.0

    qrec = apply_qfes_method_to_query(
        "q1", ext_out["q1"][0], ext_out["q1"][0], "f3_consensus_only", 0.25, 0.5, 1, 2, decompose_caption_rule_based
    )
    qdiag = compute_qfes_trace_diagnostics([qrec])
    assert qdiag["qfes_order_preservation_rate"] == 1.0

    lex = compute_lexical_adoption_rate({"q1": "a musician plays guitar on stage", "q2": "a chef cooks soup"}, ext_out, k=2)
    assert 0.0 <= lex["mean_surface_lexical_adoption_rate"] <= 1.0 and "NOT factual correctness" in lex["disclaimer"]

    wlt = compute_win_loss_tie_breakdown(
        {f"q{i}": 0.70 + 0.01 * i for i in range(8)},
        {f"q{i}": 0.68 for i in range(8)},
        stratify_by={f"q{i}": float(i) for i in range(8)},
    )
    assert wlt["overall"]["wins"] == 8 and "by_quartile" in wlt

    style = compute_indomain_vs_outofdomain_style_comparison(ext_in, ext_out, k=2)
    assert style["content_vocab_js_divergence_bits"] >= 0.0

    figs = generate_all_available_figures(
        {
            "rq1_scaling": {7: {"msrvtt_orig": 70.79, "videoufo_full": 68.52}, 5: {"msrvtt_orig": 70.86, "videoufo_full": 69.73}},
            "rq3_qfes": {"FULL k=7": {"original": 68.5, "f5_qfes_joint": 69.8, "f2a_random_span_seedA": 68.1}},
            "rq4_adaptive": {"policy_scores": {"A3": 70.2, "SimGap": 69.1}, "fixed_scores_by_k": {1: 68.4, 7: 68.5}, "oracle_upper_bound": 78.5},
            "p8b_conflict": {"state_scores": {"high_rel_high_sup": 70.0, "high_rel_low_sup": 69.2, "low_rel_high_sup": 67.5, "low_rel_low_sup": 66.0}, "downgraded_to_observational": True},
        },
        tmp_path / "figs",
    )
    assert len(figs) == 4 and all(Path(f).exists() for f in figs)


def test_watchdog_auto_stop_and_delivery_safety_and_retry_queue(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    dag_p = rt / "TASK_DAG_LIVE.json"
    atomic_write_json(
        dag_p,
        {
            "dag_status": "COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS",
            "summary": {"verdict": "COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS", "state_counts": {"COMPLETE_VERIFIED": 10, "SCIENTIFIC_FAIL": 1}, "actual_gpu_hours_total": 12.5},
            "tasks": [],
        },
    )
    (rt / "v3_runner.lock").write_text("locked\n", encoding="utf-8")
    stopped_units: list[str] = []

    rep = inspect_runtime_health(
        dag_state_path=dag_p,
        runtime_root=rt,
        min_disk_free_gb=0.0,
        proc_alive_fn=lambda pid: False,
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 0.0, "mem_used_mb": 0.0, "mem_total_mb": 48000.0},
        auto_stop_systemd_fn=lambda unit: (stopped_units.append(unit) or True),
    )
    assert rep["health_status"] == "TERMINAL_COMPLETE"
    assert stopped_units == ["uarcap-v3-watchdog.timer"]
    assert (rt / "FINAL_RUN_RECEIPT.json").exists()
    assert not (rt / "v3_runner.lock").exists()  # Stale own lock cleanly released!

    # Delivery safety audit must block prohibited weights & oversized files
    bad_dir = tmp_path / "bad_deliv"
    bad_dir.mkdir()
    (bad_dir / "model.pt").write_bytes(b"fake_weight")
    (bad_dir / "huge.json").write_bytes(b"x" * (2 * 1024 * 1024))
    audit_bad = audit_delivery_directory_safety(bad_dir, max_single_file_mb=1.0)
    assert audit_bad["safe"] is False and len(audit_bad["violations"]) == 2

    # Clean milestone packaging + dry-run/retryable Git queue + final summary markdown
    pkg = package_milestone_delivery("M1_TEST", rt, tmp_path / "deliv", dag_p, push_to_git=False)
    assert pkg["safety_audit"]["safe"] is True
    assert (tmp_path / "deliv" / "M1_TEST" / "SHA256SUMS.txt").exists()

    # Non-fatal Git push failure records PENDING_RETRY without raising!
    retry_res = attempt_resilient_git_push(tmp_path / "not_a_git_repo", "bn/test", "M1_TEST", "M1_TEST", rt / "GIT_DELIVERY_QUEUE.json", max_retries=1, dry_run=False)
    assert retry_res["pushed"] is False and retry_res["status"] == "PENDING_RETRY"

    md = generate_final_summary_markdown(load_json(dag_p), None, None, rt / "FINAL.md")
    assert md.exists() and "NOT measure factual correctness" in md.read_text(encoding="utf-8")
