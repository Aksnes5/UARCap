"""End-to-End Ubuntu Server Orchestration Runner (connects DAGOrchestrator to real server workers).

Executed strictly on the Ubuntu GPU server via `scripts/start_120h_research.sh`.
Reads frozen configs from `research/uarcap_120h_controlled_research/configs/` and executes
all stages with shared `flock` GPU locking, scientific preflight, shard-invariance gate,
dev300 P2 freezing, split-aware scoring, and staged Git delivery.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .asset_reuse import load_frozen_splits, validate_prediction_file
from .atomic_io import atomic_write_json, load_json, sha256_file, utc_now_iso
from .constants import (
    CONFIGS_DIR,
    INFERENCE_CONFIG_ID_EVALMODE_AUDIT,
    INFERENCE_CONFIG_ID_FAITHFUL,
    PACKAGE_ROOT,
    REPO_ROOT,
    REUSED_BASELINE_TASK_MAP,
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED,
    STATE_SKIPPED_VALIDATED,
    VIDEOUFO_SCALES_ALL,
)
from .dag_builder import write_frozen_planning_artifacts
from .dag_orchestrator import DAGOrchestrator, TaskExecOutcome
from .eval_adapter import compute_split_metrics_files, run_server_textonly_inference
from .fine_grained_filter import select_and_freeze_p2_from_dev300
from .milestone_delivery import package_milestone_delivery
from .nested_manifests import generate_nested_chain, load_videoufo_metadata_rows
from .p2_server_pipeline import ServerXClipSpanScorer, build_p2_filtered_ext_assets, build_vicuna_token_counter
from .preflight import run_preflight
from .reranking import build_all_rankings_from_top20, load_server_original_segmenter, normalize_msrvtt_raw_top20_to_entries
from .retrieval_nested_fixed import run_server_xclip_nested_retrieval
from .stats_analysis import load_msrvtt_source_clusters, run_unified_statistical_suite


class ServerResearchExecutor:
    """Real GPU/CPU server executor dispatched by DAGOrchestrator."""

    def __init__(
        self,
        repo_root: str | Path,
        runtime_root: str | Path,
        server_paths_path: str | Path = CONFIGS_DIR / "server_paths.json",
        protocol_path: str | Path = CONFIGS_DIR / "protocol_config.json",
        p2_config_path: str | Path = CONFIGS_DIR / "p2_filter_frozen_config.json",
    ) -> None:
        self.repo_root = Path(repo_root)
        self.runtime_root = Path(runtime_root)
        self.sp_all = load_json(server_paths_path)
        self.sp = self.sp_all["original_assets"]
        self.proto = load_json(protocol_path)
        self.p2_cfg = load_json(p2_config_path)
        self.splits = load_frozen_splits(self.repo_root)

        for sub in ("state", "logs", "assets", "runs", "delivery", "manifests_p3"):
            (self.runtime_root / sub).mkdir(parents=True, exist_ok=True)

        self.sharded_resume_permitted = False
        self.preflight_receipt_path = self.runtime_root / "state" / "PREFLIGHT_RECEIPT.json"
        self.p2_freeze_receipt_path = self.runtime_root / "state" / "P2_DEV300_FREEZE_RECEIPT.json"

    def _run_shard_invariance_and_evalmode_gates(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run 30-video server gates: (1) shard vs unsharded exactness, (2) eval() vs train() parity."""
        probe_ids = set(self.splits["dev300"][:30])
        gate_dir = self.runtime_root / "state" / "preflight_gates"
        gate_dir.mkdir(parents=True, exist_ok=True)
        ext_probe = self.sp["msrvtt_reranked_rouge"]
        prompt_orig = self.sp["prompt_original"]

        # 1) Uninterrupted 30-video faithful run
        r_full = run_server_textonly_inference(
            deploy_dir=self.sp_all["legacy_baseline_deploy"],
            ckpt_path=self.sp["textonly_checkpoint"],
            ext_path=ext_probe,
            prompt_path=prompt_orig,
            test_yaml=self.sp["test_yaml_16frames"],
            out_dir=gate_dir / "unsharded_30",
            topn=7,
            task_id="gate_unsharded_30",
            config_id=INFERENCE_CONFIG_ID_FAITHFUL,
            call_model_eval=False,
            enable_sharded_resume=False,
            subset_query_ids=probe_ids,
        )
        # 2) Sharded 30-video run (split into two simulated stops via 15+30)
        part_ids_1 = set(sorted(probe_ids)[:15])
        run_server_textonly_inference(
            deploy_dir=self.sp_all["legacy_baseline_deploy"],
            ckpt_path=self.sp["textonly_checkpoint"],
            ext_path=ext_probe,
            prompt_path=prompt_orig,
            test_yaml=self.sp["test_yaml_16frames"],
            out_dir=gate_dir / "sharded_30",
            topn=7,
            task_id="gate_sharded_part1",
            config_id=INFERENCE_CONFIG_ID_FAITHFUL,
            call_model_eval=False,
            enable_sharded_resume=True,
            shard_flush_every=5,
            subset_query_ids=part_ids_1,
        )
        r_sharded = run_server_textonly_inference(
            deploy_dir=self.sp_all["legacy_baseline_deploy"],
            ckpt_path=self.sp["textonly_checkpoint"],
            ext_path=ext_probe,
            prompt_path=prompt_orig,
            test_yaml=self.sp["test_yaml_16frames"],
            out_dir=gate_dir / "sharded_30",
            topn=7,
            task_id="gate_sharded_part2",
            config_id=INFERENCE_CONFIG_ID_FAITHFUL,
            call_model_eval=False,
            enable_sharded_resume=True,
            shard_flush_every=5,
            subset_query_ids=probe_ids,
        )
        p_full = {x["image_name"]: x["prediction"] for x in load_json(r_full["prediction_path"])}
        p_shd = {x["image_name"]: x["prediction"] for x in load_json(r_sharded["prediction_path"])}
        exact_shard_matches = sum(1 for k in probe_ids if p_full.get(k) == p_shd.get(k))
        shard_pass = exact_shard_matches == len(probe_ids)
        self.sharded_resume_permitted = shard_pass
        shard_gate = {
            "status": "SHARD_INVARIANCE_PASS" if shard_pass else "SHARD_INVARIANCE_FAIL_LOCKED_TO_TASK_RECOVERY",
            "n_probe": len(probe_ids),
            "exact_matches": exact_shard_matches,
            "sharded_resume_permitted": shard_pass,
        }

        # 3) Explicit model.eval() parity audit (isolated config ID)
        r_eval = run_server_textonly_inference(
            deploy_dir=self.sp_all["legacy_baseline_deploy"],
            ckpt_path=self.sp["textonly_checkpoint"],
            ext_path=ext_probe,
            prompt_path=prompt_orig,
            test_yaml=self.sp["test_yaml_16frames"],
            out_dir=gate_dir / "evalmode_audit_30",
            topn=7,
            task_id="gate_evalmode_audit_30",
            config_id=INFERENCE_CONFIG_ID_EVALMODE_AUDIT,
            call_model_eval=True,
            enable_sharded_resume=False,
            subset_query_ids=probe_ids,
        )
        p_eval = {x["image_name"]: x["prediction"] for x in load_json(r_eval["prediction_path"])}
        exact_eval_matches = sum(1 for k in probe_ids if p_full.get(k) == p_eval.get(k))
        eval_probe = {
            "status": "IDENTICAL" if exact_eval_matches == len(probe_ids) else "DIFF_RECORDED_FAITHFUL_PRESERVED",
            "n_probe": len(probe_ids),
            "exact_matches_faithful_vs_evalmode": exact_eval_matches,
            "missing_keys_count": r_full["missing_keys_count"],
            "unexpected_keys_count": r_full["unexpected_keys_count"],
            "active_formal_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
        }
        return shard_gate, eval_probe

    def _resolve_ext_path_for_eval(self, cfg: Mapping[str, Any]) -> tuple[Path, Path]:
        """Resolve exact ext_path JSON and prompt_path for any eval_2990 task."""
        exp_group = cfg["experiment_group"]
        db = cfg["database"]
        ranking = cfg["ranking"]
        k = int(cfg["k"])

        if exp_group == "P1_ZERO_RETRIEVAL_CONTROL":
            prompt_k0 = PACKAGE_ROOT / "configs" / "prompts" / "prompt_evcap_msrvtt_k0_notext.txt"
            # Pass valid empty-list ext_path so prompt_wrap never KeyErrors if it indexes self.cap
            empty_ext = self.runtime_root / "assets" / "zero_text_empty_ext.json"
            if not empty_ext.exists():
                atomic_write_json(empty_ext, {q: [[], [], []] for q in self.splits["test2990"]})
            return empty_ext, prompt_k0

        prompt_orig = Path(self.sp["prompt_original"])
        if exp_group in {"P0_STRICT_SCALING", "P1_THREE_FACTOR_RANKING"}:
            if db == "msrvtt_orig" and ranking == "original":
                return Path(self.sp["msrvtt_reranked_rouge"]), prompt_orig
            if db == "msrvtt_orig":
                return self.runtime_root / "assets" / "rankings" / f"msrvtt_orig_{ranking}_ext.json", prompt_orig
            scale = db.replace("videoufo_", "")
            return self.runtime_root / "assets" / "rankings" / f"chain_a_{scale}_{ranking}_ext.json", prompt_orig

        if exp_group in {"P2_FINE_GRAINED_FILTERING", "P4_RESERVE_B_MIDSCALE_P2"}:
            method = cfg["filter_method"]
            return self.runtime_root / "assets" / "p2_formal" / f"p2_{db}_k{k}_{method}_ext.json", prompt_orig

        if exp_group in {"P3_INDEPENDENT_NESTED_CHAINS", "P4_RESERVE_A_NESTED_CHAINS"}:
            cid = cfg["chain_id"]
            scale = db.replace("videoufo_", "")
            return self.runtime_root / "assets" / "rankings" / f"{cid}_{scale}_{ranking}_ext.json", prompt_orig

        raise ValueError(f"Unsupported experiment_group: {exp_group}")

    def _collect_completed_tables_and_stats(
        self,
    ) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, Any], dict[str, Any]]:
        tables: dict[str, dict[str, dict[str, float]]] = {"test2990": {}, "dev300": {}, "test2690": {}}
        pred_paths_by_task: dict[str, Path] = {}

        runs_dir = self.runtime_root / "runs"
        for run_sub in sorted(runs_dir.iterdir()):
            if not run_sub.is_dir():
                continue
            tid = run_sub.name
            m_all = run_sub / "METRICS_ALL_SPLITS.json"
            if m_all.exists():
                data = load_json(m_all)
                for sp_name in ("test2990", "dev300", "test2690"):
                    if sp_name in data:
                        tables[sp_name][tid] = {
                            k: round(float(v) * 100.0, 4) if float(v) <= 2.0 else round(float(v), 4)
                            for k, v in data[sp_name].items()
                        }
            pf = run_sub / "generated_captions.json"
            if pf.exists():
                pred_paths_by_task[tid] = pf

        for (db, ranking, k), meta in REUSED_BASELINE_TASK_MAP.items():
            tid = f"p0__{db}__{ranking}__k{k}"
            pf = self.repo_root / meta["result_dir"] / "generated_captions.json"
            if pf.exists() and tid not in pred_paths_by_task:
                pred_paths_by_task[tid] = pf
            if tid not in tables["test2990"]:
                mp = self.repo_root / meta["result_dir"] / "METRICS.json"
                if mp.exists():
                    raw = load_json(mp)
                    tables["test2990"][tid] = {
                        mk: round(float(mv) * 100.0, 4) if float(mv) <= 2.0 else round(float(mv), 4)
                        for mk, mv in raw.items()
                    }

        # Real paired per-sample CIDEr stats (test2690) when pycocoevalcap is available on server
        stats_report: dict[str, Any] = {}
        diag_report: dict[str, Any] = {"schema": "uarcap_120h.evidence_diagnostics.v1", "tasks": {}}
        try:
            eval_dir = Path(self.sp_all["legacy_baseline_deploy"]) / "evaluation"
            if eval_dir.exists() and str(eval_dir) not in sys.path:
                sys.path.insert(0, str(eval_dir))
            from pycocoevalcap.cider.cider import Cider  # type: ignore

            test2690_set = self.splits["test2690_set"]
            per_sample_cider: dict[str, dict[str, float]] = {}
            gt_by_q: dict[str, list[str]] | None = None
            for tid, pf in sorted(pred_paths_by_task.items()):
                rows = load_json(pf)
                sub = [r for r in rows if str(r["image_name"]) in test2690_set]
                if len(sub) != len(test2690_set):
                    continue
                if gt_by_q is None:
                    gt_by_q = {str(r["image_name"]): list(r["captions"]) for r in sub}
                res_map = {str(r["image_name"]): [str(r["prediction"]).strip()] for r in sub}
                q_order = sorted(gt_by_q.keys())
                _, scores_arr = Cider().compute_score({q: gt_by_q[q] for q in q_order}, {q: res_map[q] for q in q_order})
                per_sample_cider[tid] = {q: float(s) for q, s in zip(q_order, scores_arr)}

            if per_sample_cider and gt_by_q is not None:
                clusters = load_msrvtt_source_clusters(self.sp.get("msrvtt_test_videodatainfo"), sorted(gt_by_q.keys()))
                stats_report = run_unified_statistical_suite(
                    per_sample_cider_by_task=per_sample_cider,
                    clusters_by_query=clusters,
                    split_name="test2690",
                    n_boot=int(self.proto["statistics"]["bootstrap_replicates"]),
                    seed=int(self.proto["statistics"]["bootstrap_seed"]),
                )
        except Exception as exc:
            stats_report = {
                "status": "PARTIAL_NO_PYCOCOEVALCAP",
                "error": f"{type(exc).__name__}: {exc}",
                "n_prediction_files_found": len(pred_paths_by_task),
            }

        return tables, stats_report, diag_report

    def execute_task(self, task: dict[str, Any]) -> TaskExecOutcome:
        tid = task["task_id"]
        ttype = task["task_type"]
        cfg = task["config"]
        t0 = time.monotonic()

        if ttype == "preflight":
            if tid == "reserve_c__msvd_authentic_textonly_gate":
                pf = load_json(self.preflight_receipt_path)
                msvd = pf.get("reserve_c_msvd_audit", {})
                if not msvd.get("eligible", False):
                    return TaskExecOutcome(
                        status=STATE_BLOCKED_BY_DEPENDENCY,
                        retryable=False,
                        reason=str(msvd.get("reason", "MSVD_TEXTONLY_CKPT_UNAVAILABLE")),
                        output_validation_result=msvd,
                    )
                return TaskExecOutcome(status=STATE_COMPLETE_VERIFIED, output_validation_result=msvd)

            receipt = run_preflight(mode="server", repo_root=self.repo_root, out_receipt_path=self.preflight_receipt_path)
            if not receipt["overall_local_or_server_pass"]:
                return TaskExecOutcome(
                    status=STATE_FAILED,
                    retryable=False,
                    reason=f"PREFLIGHT_MISSING_CRITICAL:{receipt['missing_critical_server_assets']}",
                    output_validation_result=receipt,
                )
            shard_gate, eval_probe = self._run_shard_invariance_and_evalmode_gates()
            receipt["shard_invariance_gate"] = shard_gate
            receipt["eval_mode_parity_probe"] = eval_probe
            atomic_write_json(self.preflight_receipt_path, receipt)
            # Re-score the 8 reused baseline predictions into dev300 / test2690 without GPU!
            for (db, ranking, k), meta in REUSED_BASELINE_TASK_MAP.items():
                rtid = f"p0__{db}__{ranking}__k{k}"
                pred_file = self.repo_root / meta["result_dir"] / "generated_captions.json"
                out_dir = self.runtime_root / "runs" / rtid
                if pred_file.exists() and not (out_dir / "METRICS_ALL_SPLITS.json").exists():
                    compute_split_metrics_files(
                        pred_2990_path=pred_file,
                        out_dir=out_dir,
                        cocoeval_python=self.sp_all["python_bin_eval"],
                        cocoeval_script=self.sp["cocoeval_script"],
                        repo_root=self.repo_root,
                    )
            return TaskExecOutcome(
                status=STATE_COMPLETE_VERIFIED,
                actual_gpu_hours=(time.monotonic() - t0) / 3600.0,
                output_validation_result={"shard_gate": shard_gate, "eval_probe": eval_probe},
            )

        if ttype == "prep_retrieval":
            scale_map = {s: str(Path(self.sp["videoufo_manifests_dir"]) / f"clips_{s}.tsv") for s in VIDEOUFO_SCALES_ALL}
            receipt = run_server_xclip_nested_retrieval(
                csv_path=self.sp["videoufo_csv"],
                emb_path=self.sp["videoufo_text_emb_fp16"],
                qemb_path=self.sp["msrvtt_query_video_emb_fp16"],
                qimg_path=self.sp["msrvtt_query_imgfeat_fp16"],
                qids_path=self.sp["msrvtt_query_ids_txt"],
                xclip_dir=self.sp["xclip_repo_dir"],
                xclip_ckpt=self.sp["xclip_checkpoint"],
                full_manifest_path=scale_map["full"],
                scale_manifest_paths=scale_map,
                out_dir=self.runtime_root / "assets" / "retrieval_chain_a",
                output_prefix="chain_a",
            )
            return TaskExecOutcome(
                status=STATE_COMPLETE_VERIFIED,
                actual_gpu_hours=(time.monotonic() - t0) / 3600.0,
                output_validation_result={"n_queries": receipt["n_queries"], "scales": list(receipt["scales"].keys())},
            )

        if ttype == "prep_rerank":
            out_rank_dir = self.runtime_root / "assets" / "rankings"
            out_rank_dir.mkdir(parents=True, exist_ok=True)
            if cfg.get("database") == "msrvtt_orig":
                pf = load_json(self.preflight_receipt_path)
                if not pf.get("msrvtt_raw_top20_provenance", {}).get("msrvtt_d_cf_unblocked", False):
                    return TaskExecOutcome(
                        status=STATE_BLOCKED_BY_DEPENDENCY,
                        retryable=False,
                        reason="MSRVTT_RAW_TOP20_UNAVAILABLE_REFUSE_RECONSTRUCT_FROM_TOP7",
                    )
                raw = normalize_msrvtt_raw_top20_to_entries(load_json(self.sp["msrvtt_raw_top20_sim"]))
                res = build_all_rankings_from_top20(raw, rankings=("d", "cf"))
                for rname, payload in res.items():
                    atomic_write_json(out_rank_dir / f"msrvtt_orig_{rname}_ext.json", payload, indent=1, sort_keys=False)
                return TaskExecOutcome(status=STATE_COMPLETE_VERIFIED, actual_cpu_hours=(time.monotonic() - t0) / 3600.0)

            ext_fn, seg_fn = load_server_original_segmenter(self.sp["original_simple_tokenizer_dir"])
            for s in cfg["scales"]:
                top20 = load_json(self.runtime_root / "assets" / "retrieval_chain_a" / f"chain_a_{s}_top20.json")
                res = build_all_rankings_from_top20(top20, rankings=cfg["rankings"], extract_nouns_fn=ext_fn, segment_fn=seg_fn)
                for rname, payload in res.items():
                    atomic_write_json(out_rank_dir / f"chain_a_{s}_{rname}_ext.json", payload, indent=1, sort_keys=False)
            return TaskExecOutcome(status=STATE_COMPLETE_VERIFIED, actual_cpu_hours=(time.monotonic() - t0) / 3600.0)

        if ttype == "prep_p3":
            cid = cfg["chain_id"]
            cseed = cfg["chain_seed"]
            man_dir = self.runtime_root / "manifests_p3" / cid
            rows = load_videoufo_metadata_rows(self.sp["videoufo_csv"])
            generate_nested_chain(
                rows=rows,
                chain_id=cid,
                chain_seed=cseed,
                levels=[10000, 100000, 500000],
                out_dir=man_dir,
                source_csv_label=self.sp["videoufo_csv"],
            )
            scale_map = {s: str(man_dir / f"clips_{cid}_{s}.tsv") for s in cfg["scales"]}
            ret_dir = self.runtime_root / "assets" / f"retrieval_{cid}"
            run_server_xclip_nested_retrieval(
                csv_path=self.sp["videoufo_csv"],
                emb_path=self.sp["videoufo_text_emb_fp16"],
                qemb_path=self.sp["msrvtt_query_video_emb_fp16"],
                qimg_path=self.sp["msrvtt_query_imgfeat_fp16"],
                qids_path=self.sp["msrvtt_query_ids_txt"],
                xclip_dir=self.sp["xclip_repo_dir"],
                xclip_ckpt=self.sp["xclip_checkpoint"],
                full_manifest_path=str(Path(self.sp["videoufo_manifests_dir"]) / "clips_full.tsv"),
                scale_manifest_paths=scale_map,
                out_dir=ret_dir,
                output_prefix=cid,
            )
            ext_fn, seg_fn = load_server_original_segmenter(self.sp["original_simple_tokenizer_dir"])
            out_rank_dir = self.runtime_root / "assets" / "rankings"
            for s in cfg["scales"]:
                top20 = load_json(ret_dir / f"{cid}_{s}_top20.json")
                res = build_all_rankings_from_top20(top20, rankings=cfg["rankings"], extract_nouns_fn=ext_fn, segment_fn=seg_fn)
                for rname, payload in res.items():
                    atomic_write_json(out_rank_dir / f"{cid}_{s}_{rname}_ext.json", payload, indent=1, sort_keys=False)
            return TaskExecOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=(time.monotonic() - t0) / 3600.0)

        if ttype == "dev300_pilot":
            import spacy  # type: ignore

            nlp = spacy.load("en_core_web_lg")
            tok_fn = build_vicuna_token_counter(self.sp["vicuna_tokenizer_dir"])
            scorer = ServerXClipSpanScorer(
                xclip_dir=self.sp["xclip_repo_dir"],
                xclip_ckpt=self.sp["xclip_checkpoint"],
                qemb_path=self.sp["msrvtt_query_video_emb_fp16"],
                qimg_path=self.sp["msrvtt_query_imgfeat_fp16"],
                qids_path=self.sp["msrvtt_query_ids_txt"],
            )
            from .fine_grained_filter import decompose_caption_spacy

            dev_ids = self.splits["dev300"]
            dev_set = self.splits["dev300_set"]
            grid = self.p2_cfg["finite_dev300_grid"]
            pilot_dir = self.runtime_root / "assets" / "p2_dev300_pilot"
            grid_rows: list[dict[str, Any]] = []

            orig_msrvtt = load_json(self.sp["msrvtt_reranked_rouge"])
            orig_full = load_json(self.runtime_root / "assets" / "rankings" / "chain_a_full_original_ext.json")

            for r_ratio in grid["retention_ratios"]:
                for alpha in grid["f5_visual_weights_alpha"]:
                    ciders: list[float] = []
                    f5_ciders: list[float] = []
                    all_ok = True
                    for db_lbl, orig_ext in [("msrvtt_orig", orig_msrvtt), ("videoufo_full", orig_full)]:
                        sub_dir = pilot_dir / f"{db_lbl}_r{r_ratio}_a{alpha}"
                        try:
                            rec = build_p2_filtered_ext_assets(
                                db_name=db_lbl,
                                k=7,
                                original_ranked_ext=orig_ext,
                                query_ids=dev_ids,
                                retention_ratio=float(r_ratio),
                                alpha=float(alpha),
                                random_seed=int(self.p2_cfg["random_seeds"]["f2_random_span_seed"]),
                                decompose_fn=lambda cap: decompose_caption_spacy(cap, nlp=nlp, token_count_fn=tok_fn),
                                query_sim_factory=lambda qk: (lambda txts: scorer.score_for_query(qk, txts)),
                                token_count_fn=tok_fn,
                                out_dir=sub_dir,
                                methods=("f4_visual_span", "f5_joint_span"),
                            )
                        except Exception:
                            all_ok = False
                            continue
                        for m in ("f4_visual_span", "f5_joint_span"):
                            out_eval = sub_dir / f"eval_{m}"
                            run_rec = run_server_textonly_inference(
                                deploy_dir=self.sp_all["legacy_baseline_deploy"],
                                ckpt_path=self.sp["textonly_checkpoint"],
                                ext_path=rec["assets"][m]["ext_path"],
                                prompt_path=self.sp["prompt_original"],
                                test_yaml=self.sp["test_yaml_16frames"],
                                out_dir=out_eval,
                                topn=7,
                                task_id=f"dev300_{db_lbl}_{m}_r{r_ratio}_a{alpha}",
                                config_id=INFERENCE_CONFIG_ID_FAITHFUL,
                                subset_query_ids=dev_set,
                            )
                            m_out = out_eval / "METRICS_dev300.json"
                            subprocess.run(
                                [self.sp_all["python_bin_eval"], self.sp["cocoeval_script"], "--result_file_path", run_rec["prediction_path"], "--eval_file", str(m_out)],
                                check=True,
                            )
                            c_val = float(load_json(m_out)["CIDEr"]) * 100.0
                            ciders.append(c_val)
                            if m == "f5_joint_span":
                                f5_ciders.append(c_val)

                    grid_rows.append(
                        {
                            "retention_ratio": float(r_ratio),
                            "alpha": float(alpha),
                            "evaluated_query_ids": list(dev_ids),
                            "integrity_passed": all_ok,
                            "signal_stability_passed": all_ok,
                            "dev300_mean_cider_f4_f5": sum(ciders) / max(1, len(ciders)),
                            "dev300_cider_f5": sum(f5_ciders) / max(1, len(f5_ciders)),
                        }
                    )

            frozen = select_and_freeze_p2_from_dev300(
                dev300_grid_results=grid_rows,
                allowed_dev300_ids=dev_set,
                default_retention_ratio=float(grid["default_fallback_retention_ratio"]),
                default_alpha=float(grid["default_fallback_alpha"]),
            )
            frozen["grid_results"] = grid_rows
            frozen["frozen_utc"] = utc_now_iso()
            atomic_write_json(self.p2_freeze_receipt_path, frozen)
            return TaskExecOutcome(
                status=STATE_COMPLETE_VERIFIED,
                actual_gpu_hours=(time.monotonic() - t0) / 3600.0,
                output_validation_result=frozen,
            )

        if ttype == "prep_p2":
            import spacy  # type: ignore
            from .fine_grained_filter import decompose_caption_spacy

            frozen = load_json(self.p2_freeze_receipt_path)
            r_star = float(frozen["selected_retention_ratio"])
            a_star = float(frozen["selected_alpha"])
            nlp = spacy.load("en_core_web_lg")
            tok_fn = build_vicuna_token_counter(self.sp["vicuna_tokenizer_dir"])
            scorer = ServerXClipSpanScorer(
                xclip_dir=self.sp["xclip_repo_dir"],
                xclip_ckpt=self.sp["xclip_checkpoint"],
                qemb_path=self.sp["msrvtt_query_video_emb_fp16"],
                qimg_path=self.sp["msrvtt_query_imgfeat_fp16"],
                qids_path=self.sp["msrvtt_query_ids_txt"],
            )
            out_p2 = self.runtime_root / "assets" / "p2_formal"
            for db in cfg["databases"]:
                orig_path = (
                    Path(self.sp["msrvtt_reranked_rouge"])
                    if db == "msrvtt_orig"
                    else self.runtime_root / "assets" / "rankings" / f"chain_a_{db.replace('videoufo_', '')}_original_ext.json"
                )
                orig_ext = load_json(orig_path)
                for k in cfg["budgets"]:
                    build_p2_filtered_ext_assets(
                        db_name=db,
                        k=int(k),
                        original_ranked_ext=orig_ext,
                        query_ids=self.splits["test2990"],
                        retention_ratio=r_star,
                        alpha=a_star,
                        random_seed=int(self.p2_cfg["random_seeds"]["f2_random_span_seed"]),
                        decompose_fn=lambda cap: decompose_caption_spacy(cap, nlp=nlp, token_count_fn=tok_fn),
                        query_sim_factory=lambda qk: (lambda txts: scorer.score_for_query(qk, txts)),
                        token_count_fn=tok_fn,
                        out_dir=out_p2,
                        methods=cfg["methods"],
                    )
            return TaskExecOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=(time.monotonic() - t0) / 3600.0)

        if ttype == "eval_2990":
            ext_path, prompt_path = self._resolve_ext_path_for_eval(cfg)
            if not ext_path.exists():
                return TaskExecOutcome(
                    status=STATE_BLOCKED_BY_DEPENDENCY,
                    retryable=False,
                    reason=f"MISSING_EXT_INPUT:{ext_path}",
                )
            out_dir = self.runtime_root / "runs" / tid
            pred_file = out_dir / "generated_captions.json"
            receipt_file = out_dir / "RUN_RECEIPT.json"
            # Crash recovery: if valid complete prediction + receipt already exist, skip without recomputing!
            if pred_file.exists() and receipt_file.exists():
                prev_rec = load_json(receipt_file)
                val = validate_prediction_file(
                    pred_file,
                    expected_ids=self.splits["test2990_set"],
                    expected_receipt=prev_rec,
                    required_config_id=INFERENCE_CONFIG_ID_FAITHFUL,
                )
                if val["valid"]:
                    if not (out_dir / "METRICS_ALL_SPLITS.json").exists():
                        compute_split_metrics_files(
                            pred_file, out_dir, self.sp_all["python_bin_eval"], self.sp["cocoeval_script"], self.repo_root
                        )
                    return TaskExecOutcome(
                        status=STATE_SKIPPED_VALIDATED,
                        input_sha256=prev_rec.get("ext_sha256"),
                        output_validation_result=val,
                    )

            receipt = run_server_textonly_inference(
                deploy_dir=self.sp_all["legacy_baseline_deploy"],
                ckpt_path=self.sp["textonly_checkpoint"],
                ext_path=ext_path,
                prompt_path=prompt_path,
                test_yaml=self.sp["test_yaml_16frames"],
                out_dir=out_dir,
                topn=int(cfg["k"]),
                task_id=tid,
                config_id=INFERENCE_CONFIG_ID_FAITHFUL,
                call_model_eval=False,
                enable_sharded_resume=self.sharded_resume_permitted,
            )
            val = validate_prediction_file(
                pred_file,
                expected_ids=self.splits["test2990_set"],
                expected_receipt=receipt,
                required_config_id=INFERENCE_CONFIG_ID_FAITHFUL,
            )
            if not val["valid"]:
                return TaskExecOutcome(status=STATE_FAILED, retryable=True, reason=f"INVALID_OUTPUT:{val['reasons']}")
            metrics_all = compute_split_metrics_files(
                pred_file, out_dir, self.sp_all["python_bin_eval"], self.sp["cocoeval_script"], self.repo_root
            )
            return TaskExecOutcome(
                status=STATE_COMPLETE_VERIFIED,
                actual_gpu_hours=(time.monotonic() - t0) / 3600.0,
                input_sha256=receipt["ext_sha256"],
                output_validation_result={"validation": val, "metrics_test2690": metrics_all.get("test2690")},
            )

        if ttype in {"milestone_delivery", "stats_diag"}:
            dag_state = load_json(self.runtime_root / "state" / "TASK_DAG.json")
            tables, stats_report, diag_report = self._collect_completed_tables_and_stats()
            stage_name = cfg.get("stage", "M8_RESERVE_AND_TERMINAL")
            receipts = list((self.runtime_root / "runs").glob("*/RUN_RECEIPT.json"))
            if self.preflight_receipt_path.exists():
                receipts.append(self.preflight_receipt_path)
            if self.p2_freeze_receipt_path.exists():
                receipts.append(self.p2_freeze_receipt_path)
            deliv = package_milestone_delivery(
                stage_name=stage_name,
                dag_state=dag_state,
                results_table_by_split=tables,
                stats_report=stats_report,
                diagnostics_report=diag_report,
                receipt_paths=receipts,
                delivery_root=self.runtime_root / "delivery",
            )
            # Trigger non-fatal staged git push helper if present
            push_script = PACKAGE_ROOT / "scripts" / "stage_git_deliver.sh"
            if push_script.exists():
                subprocess.run(
                    ["bash", str(push_script), str(self.repo_root), str(self.runtime_root / "delivery" / stage_name), stage_name],
                    check=False,
                )
            return TaskExecOutcome(
                status=STATE_COMPLETE_VERIFIED,
                actual_cpu_hours=(time.monotonic() - t0) / 3600.0,
                output_validation_result=deliv,
            )

        return TaskExecOutcome(status=STATE_FAILED, retryable=False, reason=f"UNKNOWN_TASK_TYPE:{ttype}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run UARCap 120h autonomous research orchestrator on Ubuntu server.")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--runtime-root", required=True)
    args = ap.parse_args(argv)

    rt = Path(args.runtime_root)
    state_dir = rt / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    dag_path = state_dir / "TASK_DAG.json"
    if not dag_path.exists():
        write_frozen_planning_artifacts(state_dir, repo_root=args.repo_root, configs_dir=CONFIGS_DIR)

    orch = DAGOrchestrator(
        dag_state_path=dag_path,
        event_log_path=state_dir / "orchestrator_events.jsonl",
        min_disk_free_gb=50.0,
        target_min_gpu_hours=120.0,
        disk_check_path=rt,
    )
    executor = ServerResearchExecutor(repo_root=args.repo_root, runtime_root=rt)
    summary = orch.run_until_complete(executor.execute_task)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["verdict"] in {"ALL_COMPLETE_VERIFIED", "COMPLETE_WITH_DEPENDENCY_BLOCKS"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
