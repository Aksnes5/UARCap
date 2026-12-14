"""Unified V3.0 Autonomous Server Runner & Mock Dry-Run Dispatcher (P0-P10).

Implements ALL independent-review fixes end-to-end:
- P0-1: Verified historical EVCap inference contract (`eval_adapter.py`)
- P0-2: Executable Stage 1 preflight with 5-state SP00..SP10 reporting
- P0-3: Real Vicuna `PromptTokenBudgetCounter` wired into QFES, F1-F5, P5 Adaptive, P7, P8-A, P9
- P0-4: ZERO silent method substitution (missing MSVD/VidHalluc X-CLIP query bank -> BLOCKED_BY_ASSET;
        P8-A `qfes_matched_low_red` executes genuine frozen QFES, never fixed-param consensus-only!)
- P0-5: Real CUDA `fusion_train` visual tensor invariance probe (`run_p6_fusion_invariance_probe_server`)
- P0-6: Strict `require_split_cider_x100` (never defaults missing metrics to 0.0!)
- P1-1: Real `collect_and_analyze_v3_results` wired into every milestone delivery & final report
        (real stats, real figures, real P6/P7/P9 scoring, P8-B observational downgrade isolation)
- P1-2: Unconditional task-level shared GPU lock (`/home/bn/videoufo_research/gpu.lock`) acquired ONLY
        for GPU tasks + periodic sample-level progress heartbeat!
"""

from __future__ import annotations

import argparse
import contextlib
import os
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

from .adaptive_budget import (
    build_adaptive_ext_payload,
    calibrate_adaptive_policy_on_dev300,
    load_single_source_calibration_grid,
    select_k_a3_joint_qfes,
    validate_calibration_grid_consistency,
)
from .analysis_pipeline import collect_and_analyze_v3_results
from .asset_reuse import IdenticalInputPredictionRegistry, load_frozen_splits
from .atomic_io import atomic_write_json, load_json, sha256_file, utc_now_iso
from .constants import (
    CONFIGS_DIR,
    P2_METHODS,
    REPO_ROOT,
    STATE_BLOCKED_BY_ASSET,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED,
    STATE_PENDING,
    STATE_READY,
    STATE_RUNNING,
    STATE_SCIENTIFIC_FAIL,
    STATE_SKIPPED_VALIDATED,
)
from .dag_builder import write_all_v3_frozen_artifacts
from .dag_orchestrator import TaskOutcome, V3DAGOrchestrator
from .execution_policy import (
    AUTHORIZED_TERMINAL_VERDICTS,
    ROLLBACK_HOLD_FILENAME,
    VERDICT_AUTHORIZED_WORK_COMPLETE,
    VERDICT_DRAINED_FOR_MAINTENANCE,
    discover_active_policy_path,
    read_maintenance_window,
    read_research_hold,
)
from .eval_adapter import (
    ServerXClipSpanScorer,
    detect_vidhalluc_runner_cli,
    require_split_cider_x100,
    run_decoupled_fusion_eval_server,
    run_p6_fusion_invariance_probe_server,
    run_textonly_eval_server,
    run_vidhalluc_eval_server,
)
from .fusion_and_cross_dataset import (
    build_p9_vidhalluc_qfes_manifest,
    validate_msvd_authentic_config,
)
from .milestone_delivery import package_milestone_delivery
from .nested_manifests import generate_nested_chain, load_videoufo_metadata_rows
from .preflight import GATE_PASS, run_preflight
from .qfes_filter import (
    PromptTokenBudgetCounter,
    apply_qfes_method_to_query,
    decompose_caption_rule_based,
    decompose_caption_spacy,
    evaluate_qfes_four_tier_gates,
    load_vicuna_prompt_token_counter,
)
from .relevance_consensus_control import (
    build_p8a_relevance_redundancy_subset,
    build_p8b_four_state_conflict_packs,
)
from .reranking import (
    build_all_rankings_from_top20,
    load_server_original_segmenter,
    normalize_msrvtt_raw_top20_to_entries,
)
from .retrieval_nested_fixed import run_server_xclip_nested_retrieval


def _write_heartbeat(
    runtime_root: Path,
    activity: str,
    task_id: str | None = None,
    samples_done: int | None = None,
    total_samples: int | None = None,
    last_image_id: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "epoch": time.time(),
        "utc": utc_now_iso(),
        "pid": os.getpid(),
        "worker_activity": activity,
        "task_id": task_id,
    }
    if samples_done is not None:
        payload["samples_done"] = samples_done
    if total_samples is not None:
        payload["total_samples"] = total_samples
    if last_image_id is not None:
        payload["last_image_id"] = last_image_id
    atomic_write_json(runtime_root / "HEARTBEAT.json", payload)


@contextlib.contextmanager
def acquire_shared_gpu_lock_unconditional(
    lock_file_path: str | Path,
    runtime_root: Path,
    task_id: str,
    timeout_sec: float = 7200.0,
) -> Iterator[None]:
    """Unconditionally honor shared `/home/bn/videoufo_research/gpu.lock` at task granularity (P1-2).

    Opens the lock file in append mode (creating it if absent) and NEVER unlinks/deletes it.
    Releases immediately upon exiting the GPU task so CPU reranking/stats/Git never hold the GPU lock!
    """
    lp = Path(lock_file_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lp, "a+", encoding="utf-8")
    locked = False
    try:
        try:
            import fcntl  # POSIX / Ubuntu server

            _write_heartbeat(runtime_root, "WAITING_GPU_LOCK", task_id)
            deadline = time.monotonic() + float(timeout_sec)
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting {timeout_sec}s on shared GPU lock: {lp}")
                    _write_heartbeat(runtime_root, "WAITING_GPU_LOCK", task_id)
                    time.sleep(5.0)
        except ImportError:
            # Windows dry-run has no fcntl; no-op outside POSIX server
            pass
        _write_heartbeat(runtime_root, "GPU_INFERENCE_ACTIVE", task_id)
        yield
    finally:
        if locked:
            try:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        fh.close()


def _load_msrvtt_gt_refs(videodatainfo_path: str | Path) -> dict[str, list[str]]:
    p = Path(videodatainfo_path)
    if not p.exists():
        return {}
    data = load_json(p)
    refs: dict[str, list[str]] = {}
    for s in data.get("sentences", []):
        vid = str(s["video_id"])
        key = f"datasets/MSRVTT-v2/videos/{vid}.mp4"
        refs.setdefault(key, []).append(str(s["caption"]))
    return refs


def _load_msvd_gt_refs(msvd_gt_path: str | Path) -> dict[str, list[str]]:
    p = Path(msvd_gt_path)
    if not p.exists():
        return {}
    data = load_json(p)
    refs: dict[str, list[str]] = {}

    def _add_ref(raw_id: str, caption: str) -> None:
        refs.setdefault(raw_id, []).append(caption)
        stem = Path(raw_id).stem
        canon = f"datasets/MSVD/videos/{stem}.avi"
        if canon != raw_id:
            refs.setdefault(canon, []).append(caption)
        if stem != raw_id:
            refs.setdefault(stem, []).append(caption)

    if isinstance(data, dict):
        if "annotations" in data:
            for a in data["annotations"]:
                _add_ref(str(a["image_id"]), str(a["caption"]))
        elif "sentences" in data:
            for s in data["sentences"]:
                _add_ref(str(s["video_id"]), str(s["caption"]))
        else:
            for k, v in data.items():
                if isinstance(v, list):
                    for cap in v:
                        _add_ref(str(k), str(cap))
    return refs


def _build_sim_lookup_for_reranked(
    top20_entries: Mapping[str, list[dict[str, Any]]],
    reranked_payload: Mapping[str, list[Any]],
) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for qid, payload in reranked_payload.items():
        cap2sim = {str(e["caption"]): float(e.get("score", 0.0)) for e in top20_entries.get(qid, [])}
        out[qid] = [cap2sim.get(str(c), 0.0) for c in payload[0][:7]]
    return out


class V3TaskDispatcher:
    """Real server + deterministic local dry-run executor for all V3.0 DAG task types."""

    def __init__(
        self,
        runtime_root: str | Path,
        repo_root: str | Path = REPO_ROOT,
        configs_dir: str | Path = CONFIGS_DIR,
        mode: str = "server",
        push_to_git: bool = False,
    ) -> None:
        self.runtime_root = Path(runtime_root)
        self.repo_root = Path(repo_root)
        self.configs_dir = Path(configs_dir)
        self.mode = mode
        self.push_to_git = push_to_git

        self.server_paths = load_json(self.configs_dir / "server_paths.json")
        self.proto_cfg = load_json(self.configs_dir / "protocol_v3_config.json")
        self.qfes_cfg = load_json(self.configs_dir / "qfes_frozen_config.json")
        self.adp_cfg = load_json(self.configs_dir / "adaptive_budget_config.json")
        self.xmod_cfg = load_json(self.configs_dir / "cross_model_p6_p9_config.json")
        self.splits = load_frozen_splits(self.repo_root)
        self.registry = IdenticalInputPredictionRegistry(self.runtime_root / "IDENTICAL_INPUT_REGISTRY.json")

        self._xclip_scorer: ServerXClipSpanScorer | None = None
        self._msvd_xclip_scorer: ServerXClipSpanScorer | None = None
        self._vidhalluc_xclip_scorer: ServerXClipSpanScorer | None = None
        self._prompt_counter: PromptTokenBudgetCounter | None = None
        self._refs_msrvtt: dict[str, list[str]] | None = None
        self._refs_msvd: dict[str, list[str]] | None = None
        self._shard_resume_authorized: bool = False

    def _get_prompt_counter(self) -> PromptTokenBudgetCounter:
        """Load real Vicuna LlamaTokenizer full-prompt counter on server (P0-3: never regex fallback on server!)."""
        if self._prompt_counter is None:
            a = self.server_paths["original_assets"]
            self._prompt_counter = load_vicuna_prompt_token_counter(
                vicuna_tokenizer_dir=a["vicuna_tokenizer_dir"],
                prompt_template_path=a["prompt_original"],
            )
        return self._prompt_counter

    def _get_msrvtt_refs(self) -> dict[str, list[str]]:
        if self._refs_msrvtt is None:
            self._refs_msrvtt = _load_msrvtt_gt_refs(self.server_paths["original_assets"]["msrvtt_test_videodatainfo"])
        return self._refs_msrvtt

    def _get_msvd_refs(self) -> dict[str, list[str]]:
        if self._refs_msvd is None:
            self._refs_msvd = _load_msvd_gt_refs(self.server_paths["original_assets"].get("msvd_test_gt_json", ""))
        return self._refs_msvd

    def _get_xclip_scorer(self) -> ServerXClipSpanScorer:
        if self._xclip_scorer is None:
            a = self.server_paths["original_assets"]
            self._xclip_scorer = ServerXClipSpanScorer(
                xclip_dir=a["xclip_repo_dir"],
                xclip_ckpt=a["xclip_checkpoint"],
                qemb_path=a["msrvtt_query_video_emb_fp16"],
                qimg_path=a["msrvtt_query_imgfeat_fp16"],
                qids_path=a["msrvtt_query_ids_txt"],
            )
        return self._xclip_scorer

    def _get_msvd_xclip_scorer(self) -> ServerXClipSpanScorer | None:
        if self._msvd_xclip_scorer is None:
            a = self.server_paths["original_assets"]
            if all(Path(a[k]).exists() for k in ("msvd_query_video_emb_fp16", "msvd_query_imgfeat_fp16", "msvd_query_ids_txt")):
                self._msvd_xclip_scorer = ServerXClipSpanScorer(
                    xclip_dir=a["xclip_repo_dir"],
                    xclip_ckpt=a["xclip_checkpoint"],
                    qemb_path=a["msvd_query_video_emb_fp16"],
                    qimg_path=a["msvd_query_imgfeat_fp16"],
                    qids_path=a["msvd_query_ids_txt"],
                    key_prefix="",
                    key_suffix="",
                )
        return self._msvd_xclip_scorer

    def _get_vidhalluc_xclip_scorer(self) -> ServerXClipSpanScorer | None:
        if self._vidhalluc_xclip_scorer is None:
            a = self.server_paths["original_assets"]
            req = ("vidhalluc_query_video_emb_fp16", "vidhalluc_query_imgfeat_fp16", "vidhalluc_query_ids_txt")
            if all(k in a and Path(a[k]).exists() for k in req):
                self._vidhalluc_xclip_scorer = ServerXClipSpanScorer(
                    xclip_dir=a["xclip_repo_dir"],
                    xclip_ckpt=a["xclip_checkpoint"],
                    qemb_path=a["vidhalluc_query_video_emb_fp16"],
                    qimg_path=a["vidhalluc_query_imgfeat_fp16"],
                    qids_path=a["vidhalluc_query_ids_txt"],
                    key_prefix="",
                    key_suffix="",
                )
        return self._vidhalluc_xclip_scorer

    def _get_decompose_fn(self) -> Any:
        if self.mode == "server":
            import spacy  # type: ignore

            nlp = spacy.load("en_core_web_lg")
            return lambda c: decompose_caption_spacy(c, nlp)
        return decompose_caption_rule_based

    def _make_sample_heartbeat_fn(self, tid: str) -> Any:
        return lambda done, tot, img: _write_heartbeat(
            self.runtime_root, "GPU_INFERENCE_ACTIVE", tid, samples_done=done, total_samples=tot, last_image_id=img
        )

    def _resolve_ext_path_for_eval(self, task: Mapping[str, Any]) -> Path:
        cfg = task["config"]
        phase = str(cfg.get("phase", task["phase"]))
        db = str(cfg.get("database", ""))
        assets_root = self.runtime_root / "assets"
        if phase == "P0":
            if db == "msrvtt_orig":
                return Path(self.server_paths["original_assets"]["msrvtt_reranked_rouge"])
            sc = db.replace("videoufo_", "")
            return assets_root / "reranked" / f"chain_a_{sc}_original.json"
        if phase == "P1":
            if db == "none":
                return self.runtime_root / "runs" / task["task_id"] / "k0_empty_ext.json"
            rk = str(cfg["ranking"])
            if db == "msrvtt_orig":
                return assets_root / "reranked" / f"msrvtt_orig_{rk}.json"
            sc = db.replace("videoufo_", "")
            return assets_root / "reranked" / f"chain_a_{sc}_{rk}.json"
        if phase in {"P2", "P3"}:
            return assets_root / "qfes" / f"{db}__{cfg['filter_method']}__k{cfg['k']}.json"
        if phase in {"P4A", "P4B"}:
            cid = str(cfg["chain_id"])
            sc = db.replace("videoufo_", "")
            return assets_root / "reranked" / f"{cid}_{sc}_original.json"
        if phase == "P5":
            return assets_root / "adaptive" / f"{db}__{cfg['adaptive_policy']}.json"
        if phase == "P8A":
            return assets_root / "p8a" / f"{db}__{cfg['control_arm']}__k{cfg['k']}.json"
        if phase == "P8B":
            return assets_root / "p8b" / f"{db}__{cfg['conflict_state']}__k{cfg['k']}.json"
        if phase == "P10":
            sc = db.replace("videoufo_", "")
            return assets_root / "reranked" / f"chain_a_{sc}_{cfg['ranking']}.json"
        raise ValueError(f"Cannot resolve ext_path for task {task['task_id']}")

    # Task types that may initialize CUDA X-CLIP scorers even when est_gpu_hours == 0.0 (BUG A-02).
    CUDA_PREP_TASK_TYPES = frozenset({"prep_p2_assets", "prep_p8a", "msvd_gate", "vidhalluc_gate"})
    # Fixes F03 (P2): determine GPU lock requirement by true task capability rather than `est_gpu_hours > 0`
    # alone so even a zero-estimated `eval_2990` (e.g. reused slot) can never bypass GPU mutex protection!
    GPU_REQUIRED_TASK_TYPES = frozenset(
        {
            "preflight",
            "prep_retrieval",
            "dev300_qfes_gate",
            "prep_p2_assets",
            "prep_p5_adaptive",
            "prep_nested_chain",
            "prep_p8a",
            "fusion_gate",
            "msvd_gate",
            "vidhalluc_gate",
            "eval_2990",
            "eval_fusion_2990",
            "eval_msvd_670",
            "eval_vidhalluc",
        }
    )

    @classmethod
    def task_requires_gpu_lock(cls, task: Mapping[str, Any]) -> bool:
        ttype = str(task.get("task_type", ""))
        return (
            ttype in cls.GPU_REQUIRED_TASK_TYPES
            or ttype in cls.CUDA_PREP_TASK_TYPES
            or float(task.get("est_gpu_hours", 0.0)) > 0.0
        )

    def _materialize_p5_a3_asset_if_ready(self, db: str) -> Path | None:
        """Lazy on-demand materialization of P5-A3 (`a3_joint_qfes_adaptive`) once QFES utility JSON exists.

        Resolves BUG A-01 and pins exact calibration & utility SHA256 provenance (F02).
        Never fabricates A3 when genuine QFES utility JSON or calibration receipt is missing.
        """
        assets = self.server_paths["original_assets"]
        assets_root = self.runtime_root / "assets"
        a_out = assets_root / "adaptive"
        target_p = a_out / f"{db}__a3_joint_qfes_adaptive.json"
        if target_p.exists():
            return target_p

        util_p = assets_root / "qfes" / f"{db}__f5_cap_utility__k7.json"
        cal_p = a_out / "P5_DEV300_CALIBRATION_RECEIPT.json"
        if not (util_p.exists() and cal_p.exists()):
            return None

        frozen_cal = load_json(cal_p)
        frozen_params = dict(frozen_cal.get("params", {}))
        if db == "msrvtt_orig":
            raw_p = Path(assets["msrvtt_raw_top20_sim"])
            if not raw_p.exists():
                return None
            top20_db = normalize_msrvtt_raw_top20_to_entries(load_json(raw_p))
            orig_r = load_json(assets["msrvtt_reranked_rouge"])
        else:
            sc = db.replace("videoufo_", "")
            top20_p = assets_root / "retrieval" / f"chain_a_{sc}_top20.json"
            orig_p = assets_root / "reranked" / f"chain_a_{sc}_original.json"
            if not (top20_p.exists() and orig_p.exists()):
                return None
            top20_db = load_json(top20_p)
            orig_r = load_json(orig_p)

        sim_db = _build_sim_lookup_for_reranked(top20_db, orig_r)
        util_db = load_json(util_p)
        prompt_counter = self._get_prompt_counter()
        a_out.mkdir(parents=True, exist_ok=True)
        ext_p, diag_p = build_adaptive_ext_payload(
            self.splits["test2990"],
            orig_r,
            policy="a3_joint_qfes_adaptive",
            params=frozen_params,
            sim_lookup=sim_db,
            qfes_cap_utility=util_db,
            prompt_counter=prompt_counter,
        )
        diag_p["calibration_policy_used"] = frozen_cal.get("calibration_policy_used", "unknown_legacy_receipt")
        diag_p["calibration_receipt_sha256"] = sha256_file(cal_p)
        diag_p["qfes_utility_sha256"] = sha256_file(util_p)
        atomic_write_json(target_p, ext_p, indent=1, sort_keys=False)
        atomic_write_json(a_out / f"{db}__a3_joint_qfes_adaptive__diag.json", diag_p)
        return target_p

    def execute_task(self, task: dict[str, Any]) -> TaskOutcome:
        tid = task["task_id"]
        ttype = task["task_type"]
        if self.mode == "mock_dry_run":
            _write_heartbeat(self.runtime_root, f"MOCK:{ttype}", tid)
            return TaskOutcome(
                status=STATE_COMPLETE_VERIFIED,
                actual_gpu_hours=0.0,
                actual_cpu_hours=0.0001,
                scientific_validity_note="MOCK_LOCAL_CPU_DRY_RUN",
            )

        needs_gpu = self.task_requires_gpu_lock(task)
        lock_ctx = (
            acquire_shared_gpu_lock_unconditional(
                self.server_paths["gpu_lock_file"],
                self.runtime_root,
                tid,
                timeout_sec=float(self.proto_cfg["gpu_budget"].get("gpu_lock_wait_sec", 7200)),
            )
            if needs_gpu
            else contextlib.nullcontext()
        )
        if not needs_gpu:
            _write_heartbeat(self.runtime_root, f"CPU:{ttype}", tid)

        with lock_ctx:
            return self._execute_task_server_inner(task)

    def _execute_task_server_inner(self, task: dict[str, Any]) -> TaskOutcome:
        tid = task["task_id"]
        ttype = task["task_type"]
        t0 = time.monotonic()
        assets = self.server_paths["original_assets"]
        assets_root = self.runtime_root / "assets"
        refs = self._get_msrvtt_refs()
        split_lists = {
            "test2990": self.splits["test2990"],
            "dev300": self.splits["dev300"],
            "test2690": self.splits["test2690"],
        }

        if ttype == "preflight":
            rec = run_preflight(
                mode="server",
                repo_root=self.repo_root,
                server_paths_path=self.configs_dir / "server_paths.json",
                out_receipt_path=self.runtime_root / "preflight" / "PREFLIGHT_RECEIPT.json",
            )
            self._shard_resume_authorized = bool(rec.get("shard_resume_authorized", False))
            if not rec["core_launch_gate_pass"]:
                return TaskOutcome(
                    status=STATE_BLOCKED_BY_ASSET,
                    reason=f"CORE_PREFLIGHT_FAILED:{ {k: v['status'] for k, v in rec['per_check_status'].items()} }",
                    output_validation_result=rec,
                )
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, output_validation_result={"disk_free_gb": rec["disk_free_gb"], "shard_resume_authorized": self._shard_resume_authorized})

        if ttype == "prep_retrieval":
            scales = list(task["config"]["scales"])
            m_dir = Path(assets["videoufo_manifests_dir"])
            scale_map = {s: m_dir / f"clips_{s}.tsv" for s in scales}
            rec = run_server_xclip_nested_retrieval(
                csv_path=assets["videoufo_csv"],
                emb_path=assets["videoufo_text_emb_fp16"],
                qemb_path=assets["msrvtt_query_video_emb_fp16"],
                qimg_path=assets["msrvtt_query_imgfeat_fp16"],
                qids_path=assets["msrvtt_query_ids_txt"],
                xclip_dir=assets["xclip_repo_dir"],
                xclip_ckpt=assets["xclip_checkpoint"],
                full_manifest_path=m_dir / "clips_full.tsv",
                scale_manifest_paths=scale_map,
                out_dir=assets_root / "retrieval",
                output_prefix="chain_a",
            )
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=(time.monotonic() - t0) / 3600.0, output_validation_result={"n_scales": len(rec["scales"])})

        if ttype == "prep_rerank":
            out_dir = assets_root / "reranked"
            out_dir.mkdir(parents=True, exist_ok=True)
            if task["config"].get("database") == "msrvtt_orig":
                raw_p = Path(assets["msrvtt_raw_top20_sim"])
                if not raw_p.exists():
                    return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason="SP05_MSRVTT_RAW_TOP20_MISSING")
                norm = normalize_msrvtt_raw_top20_to_entries(load_json(raw_p))
                ranked = build_all_rankings_from_top20(norm, rankings=("d", "cf"))
                for rk, payload in ranked.items():
                    atomic_write_json(out_dir / f"msrvtt_orig_{rk}.json", payload, indent=1, sort_keys=False)
                return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_cpu_hours=(time.monotonic() - t0) / 3600.0)
            extract_fn, seg_fn = load_server_original_segmenter(assets["original_simple_tokenizer_dir"])
            for sc in task["config"]["scales"]:
                top20 = load_json(assets_root / "retrieval" / f"chain_a_{sc}_top20.json")
                ranked = build_all_rankings_from_top20(top20, rankings=("original", "d", "cf"), extract_nouns_fn=extract_fn, segment_fn=seg_fn)
                for rk, payload in ranked.items():
                    atomic_write_json(out_dir / f"chain_a_{sc}_{rk}.json", payload, indent=1, sort_keys=False)
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_cpu_hours=(time.monotonic() - t0) / 3600.0)

        if ttype == "dev300_qfes_gate":
            # P0-3: Real Vicuna tokenizer + exact full-prompt token budget; P0-6: strict require_split_cider_x100
            prompt_counter = self._get_prompt_counter()
            scorer = self._get_xclip_scorer()
            decomp = self._get_decompose_fn()
            top20_full = load_json(assets_root / "retrieval" / "chain_a_full_top20.json")
            orig_full = load_json(assets_root / "reranked" / "chain_a_full_original.json")
            grid = self.qfes_cfg["finite_dev300_grid"]
            seed_a = int(self.qfes_cfg["random_seeds"]["f2a_seed"])
            seed_b = int(self.qfes_cfg["random_seeds"]["f2b_seed"])
            dev_dir = self.runtime_root / "runs" / "dev300_qfes_grid"
            dev_dir.mkdir(parents=True, exist_ok=True)
            dev_splits = {"dev300": self.splits["dev300"]}

            orig_dev_res = run_textonly_eval_server(
                task_id="dev300__full__original__k7",
                ext_path=assets_root / "reranked" / "chain_a_full_original.json",
                out_dir=dev_dir / "original_k7",
                k=7,
                server_paths=self.server_paths,
                expected_ids=self.splits["dev300_set"],
                ordered_ids=self.splits["dev300"],
                registry=self.registry,
                refs_by_id=refs,
                split_id_lists=dev_splits,
                heartbeat_fn=self._make_sample_heartbeat_fn(tid),
            )
            dev300_orig_cider = require_split_cider_x100(orig_dev_res, "dev300")

            grid_history: list[dict[str, Any]] = []
            best_combo = {"deletion_ratio": float(grid["default_fallback_deletion_ratio"]), "alpha": float(grid["default_fallback_alpha"])}
            best_f5_cider = -1e9
            for dr in grid["deletion_ratios"]:
                for al in grid["joint_visual_weights_alpha"]:
                    tag = f"f5_dr{int(round(dr * 100))}_a{int(round(al * 100))}"
                    ext_f5: dict[str, list[Any]] = {}
                    for qid in self.splits["dev300"]:
                        p_caps = [str(e["caption"]) for e in top20_full[qid][:20]]
                        p_cids = [list(e.get("clip_ids", [])) for e in top20_full[qid][:20]]
                        orig_k7 = [str(c) for c in orig_full[qid][0][:7]]
                        rec = apply_qfes_method_to_query(
                            query_id=qid, pool_top20_captions=p_caps, original_topk_captions=orig_k7,
                            method="f5_qfes_joint", deletion_ratio=float(dr), alpha=float(al),
                            seed_a=seed_a, seed_b=seed_b, decompose_fn=decomp, pool_clip_ids=p_cids,
                            query_text_sim_fn=scorer.make_query_scorer(qid), prompt_counter=prompt_counter,
                        )
                        ext_f5[qid] = [rec["filtered_captions"], orig_full[qid][1][: len(rec["filtered_captions"])], orig_full[qid][2][: len(rec["filtered_captions"])]]
                    ep = dev_dir / f"{tag}_ext.json"
                    atomic_write_json(ep, ext_f5, indent=1, sort_keys=False)
                    ev = run_textonly_eval_server(
                        task_id=f"dev300__{tag}", ext_path=ep, out_dir=dev_dir / tag, k=7,
                        server_paths=self.server_paths, expected_ids=self.splits["dev300_set"], ordered_ids=self.splits["dev300"],
                        registry=self.registry, refs_by_id=refs, split_id_lists=dev_splits,
                        heartbeat_fn=self._make_sample_heartbeat_fn(tid),
                    )
                    cider = require_split_cider_x100(ev, "dev300")
                    grid_history.append({"deletion_ratio": float(dr), "alpha": float(al), "dev300_cider_x100": cider})
                    if cider > best_f5_cider:
                        best_f5_cider = cider
                        best_combo = {"deletion_ratio": float(dr), "alpha": float(al)}

            recs_by_m: dict[str, list[dict[str, Any]]] = {m: [] for m in P2_METHODS}
            dev_cider_by_m: dict[str, float] = {"f5_qfes_joint": best_f5_cider}
            for m in P2_METHODS:
                ext_m: dict[str, list[Any]] = {}
                for qid in self.splits["dev300"]:
                    p_caps = [str(e["caption"]) for e in top20_full[qid][:20]]
                    p_cids = [list(e.get("clip_ids", [])) for e in top20_full[qid][:20]]
                    orig_k7 = [str(c) for c in orig_full[qid][0][:7]]
                    rec = apply_qfes_method_to_query(
                        query_id=qid, pool_top20_captions=p_caps, original_topk_captions=orig_k7,
                        method=m, deletion_ratio=best_combo["deletion_ratio"], alpha=best_combo["alpha"],
                        seed_a=seed_a, seed_b=seed_b, decompose_fn=decomp, pool_clip_ids=p_cids,
                        query_text_sim_fn=scorer.make_query_scorer(qid) if m in {"f4_visual_only", "f5_qfes_joint"} else None,
                        prompt_counter=prompt_counter,
                    )
                    recs_by_m[m].append(rec)
                    ext_m[qid] = [rec["filtered_captions"], orig_full[qid][1][: len(rec["filtered_captions"])], orig_full[qid][2][: len(rec["filtered_captions"])]]
                if m in {"f2a_random_span_seedA", "f2b_random_span_seedB"}:
                    ep = dev_dir / f"frozen_{m}_ext.json"
                    atomic_write_json(ep, ext_m, indent=1, sort_keys=False)
                    ev = run_textonly_eval_server(
                        task_id=f"dev300__frozen__{m}", ext_path=ep, out_dir=dev_dir / f"frozen_{m}", k=7,
                        server_paths=self.server_paths, expected_ids=self.splits["dev300_set"], ordered_ids=self.splits["dev300"],
                        registry=self.registry, refs_by_id=refs, split_id_lists=dev_splits,
                        heartbeat_fn=self._make_sample_heartbeat_fn(tid),
                    )
                    dev_cider_by_m[m] = require_split_cider_x100(ev, "dev300")

            gate_res = evaluate_qfes_four_tier_gates(
                recs_by_m,
                dev300_cider_by_method=dev_cider_by_m,
                dev300_original_k7_cider=dev300_orig_cider,
                allowed_dev300_ids=self.splits["dev300_set"],
                gate_cfg=self.qfes_cfg["scientific_gates"],
            )
            gate_res["frozen_hyperparams"] = best_combo
            gate_res["tokenizer_provenance"] = prompt_counter.tokenizer_provenance
            gate_res["dev300_grid_history"] = grid_history
            gate_res["dev300_original_k7_cider_x100"] = dev300_orig_cider
            gate_res["dev300_cider_by_method_x100"] = dev_cider_by_m
            atomic_write_json(self.runtime_root / "preflight" / "QFES_DEV300_GATE_REPORT.json", gate_res)
            if not gate_res["p2_formal_authorized"]:
                return TaskOutcome(status=STATE_SCIENTIFIC_FAIL, reason="QFES_DEV300_GATES_1_TO_3_FAILED", output_validation_result=gate_res)
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=(time.monotonic() - t0) / 3600.0, output_validation_result=gate_res)

        if ttype == "qfes_extension_gate":
            gpath = self.runtime_root / "preflight" / "QFES_DEV300_GATE_REPORT.json"
            if not gpath.exists():
                return TaskOutcome(status=STATE_SCIENTIFIC_FAIL, reason="QFES_GATE_REPORT_MISSING")
            g = load_json(gpath)
            if not g.get("gate_4_extension_authorized", False):
                return TaskOutcome(status=STATE_SCIENTIFIC_FAIL, reason="QFES_GATE_4_EXTENSION_NOT_AUTHORIZED", output_validation_result=g)
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, output_validation_result=g)

        if ttype == "prep_p2_assets":
            prompt_counter = self._get_prompt_counter()
            g = load_json(self.runtime_root / "preflight" / "QFES_DEV300_GATE_REPORT.json")
            hp = g["frozen_hyperparams"]
            scorer = self._get_xclip_scorer()
            decomp = self._get_decompose_fn()
            seed_a = int(self.qfes_cfg["random_seeds"]["f2a_seed"])
            seed_b = int(self.qfes_cfg["random_seeds"]["f2b_seed"])
            q_out = assets_root / "qfes"
            q_out.mkdir(parents=True, exist_ok=True)
            for db in task["config"]["databases"]:
                if db == "msrvtt_orig":
                    top20 = normalize_msrvtt_raw_top20_to_entries(load_json(assets["msrvtt_raw_top20_sim"]))
                    orig_r = load_json(assets["msrvtt_reranked_rouge"])
                else:
                    sc = db.replace("videoufo_", "")
                    top20 = load_json(assets_root / "retrieval" / f"chain_a_{sc}_top20.json")
                    orig_r = load_json(assets_root / "reranked" / f"chain_a_{sc}_original.json")
                for k in task["config"]["budgets"]:
                    for method in task["config"]["methods"]:
                        ext_m: dict[str, list[Any]] = {}
                        qfes_cap_util: dict[str, list[float]] = {}
                        for qi, qid in enumerate(self.splits["test2990"], 1):
                            if qi == 1 or qi % 250 == 0 or qi == len(self.splits["test2990"]):
                                _write_heartbeat(
                                    self.runtime_root,
                                    f"PREP_P2:{db}:{method}:k{k}",
                                    tid,
                                    samples_done=qi,
                                    total_samples=len(self.splits["test2990"]),
                                    last_image_id=qid,
                                )
                            p_caps = [str(e["caption"]) for e in top20[qid][:20]]
                            p_cids = [list(e.get("clip_ids", [])) for e in top20[qid][:20]]
                            ok_caps = [str(c) for c in orig_r[qid][0][:k]]
                            rec = apply_qfes_method_to_query(
                                query_id=qid, pool_top20_captions=p_caps, original_topk_captions=ok_caps,
                                method=method, deletion_ratio=float(hp["deletion_ratio"]), alpha=float(hp["alpha"]),
                                seed_a=seed_a, seed_b=seed_b, decompose_fn=decomp, pool_clip_ids=p_cids,
                                query_text_sim_fn=scorer.make_query_scorer(qid) if method in {"f4_visual_only", "f5_qfes_joint"} else None,
                                prompt_counter=prompt_counter,
                            )
                            ext_m[qid] = [rec["filtered_captions"], orig_r[qid][1][: len(rec["filtered_captions"])], orig_r[qid][2][: len(rec["filtered_captions"])]]
                            if method == "f5_qfes_joint" and k == 7:
                                per_cap_u = []
                                for tr in rec["traces"]:
                                    ss = [v["joint_qfes_score"] for v in tr["span_scores"].values()]
                                    per_cap_u.append(float(sum(ss) / len(ss)) if ss else 0.0)
                                qfes_cap_util[qid] = per_cap_u
                        atomic_write_json(q_out / f"{db}__{method}__k{k}.json", ext_m, indent=1, sort_keys=False)
                        if qfes_cap_util:
                            atomic_write_json(q_out / f"{db}__f5_cap_utility__k7.json", qfes_cap_util, indent=1, sort_keys=False)
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=(time.monotonic() - t0) / 3600.0)

        if ttype == "prep_p5_adaptive":
            prompt_counter = self._get_prompt_counter()
            a_out = assets_root / "adaptive"
            a_out.mkdir(parents=True, exist_ok=True)
            dev_dir = self.runtime_root / "runs" / "dev300_p5_calib"
            dev_splits = {"dev300": self.splits["dev300"]}

            top20_full = load_json(assets_root / "retrieval" / "chain_a_full_top20.json")
            orig_full = load_json(assets_root / "reranked" / "chain_a_full_original.json")
            sim_full = _build_sim_lookup_for_reranked(top20_full, orig_full)
            util_p = assets_root / "qfes" / "videoufo_full__f5_cap_utility__k7.json"
            util_full = load_json(util_p) if util_p.exists() else None
            calib_pol = "a3_joint_qfes_adaptive" if util_full is not None else "a1_query_relevance_adaptive"

            cand_grid, grid_meta = load_single_source_calibration_grid(
                self.adaptive_cfg, use_historical_29ec97d_grid=False
            )
            calib_rows: list[dict[str, Any]] = []
            for idx, cp in enumerate(cand_grid):
                ext_d, diag_d = build_adaptive_ext_payload(
                    self.splits["dev300"], orig_full, policy=calib_pol, params=cp,
                    sim_lookup=sim_full, qfes_cap_utility=util_full, prompt_counter=prompt_counter,
                )
                ep = dev_dir / f"calib_cand_{idx}_ext.json"
                atomic_write_json(ep, ext_d, indent=1, sort_keys=False)
                ev = run_textonly_eval_server(
                    task_id=f"dev300__p5_cand_{idx}", ext_path=ep, out_dir=dev_dir / f"calib_cand_{idx}", k=7,
                    server_paths=self.server_paths, expected_ids=self.splits["dev300_set"], ordered_ids=self.splits["dev300"],
                    registry=self.registry, refs_by_id=refs, split_id_lists=dev_splits,
                    heartbeat_fn=self._make_sample_heartbeat_fn(tid),
                )
                cider = require_split_cider_x100(ev, "dev300")
                per_sample_dev = ev.get("splits", {}).get("dev300", {}).get("per_sample_cider")
                eval_ids_actual = sorted(per_sample_dev.keys()) if isinstance(per_sample_dev, dict) else list(self.splits["dev300"])
                calib_rows.append(
                    {
                        "params": cp,
                        "dev300_cider": cider,
                        "mean_k": diag_d["mean_k"],
                        "evaluated_query_ids": eval_ids_actual,
                        "per_sample_scores": per_sample_dev,
                        "evaluator_identity": ev.get("evaluator_identity"),
                    }
                )

            default_fb = self.adaptive_cfg.get("finite_dev300_calibration_grid", {}).get("default_fallback", cand_grid[len(cand_grid) // 2])
            frozen_cal = calibrate_adaptive_policy_on_dev300(
                calib_rows,
                self.splits["dev300_set"],
                default_fb,
                expected_num_candidates=len(cand_grid),
            )
            # Fixes F02 + S02: pin exact calibration policy, grid provenance, consistency check, and A2 inheritance disclosure!
            frozen_cal["calibration_policy_used"] = calib_pol
            frozen_cal["a2_parameter_inheritance_only"] = True
            frozen_cal["calibration_grid_meta"] = grid_meta
            frozen_cal["executed_calibration_grid"] = cand_grid
            frozen_cal["grid_consistency"] = validate_calibration_grid_consistency(
                self.adaptive_cfg, cand_grid, frozen_cal.get("params")
            )
            frozen_cal["calibration_utility_present"] = util_full is not None
            frozen_cal["calibration_utility_sha256"] = sha256_file(util_p) if util_p.exists() else None
            frozen_params = dict(frozen_cal["params"])
            atomic_write_json(a_out / "P5_DEV300_CALIBRATION_RECEIPT.json", frozen_cal)

            for db in task["config"]["databases"]:
                if db == "msrvtt_orig":
                    if not Path(assets["msrvtt_raw_top20_sim"]).exists():
                        continue
                    top20_db = normalize_msrvtt_raw_top20_to_entries(load_json(assets["msrvtt_raw_top20_sim"]))
                    orig_r = load_json(assets["msrvtt_reranked_rouge"])
                else:
                    sc = db.replace("videoufo_", "")
                    top20_db = load_json(assets_root / "retrieval" / f"chain_a_{sc}_top20.json")
                    orig_r = load_json(assets_root / "reranked" / f"chain_a_{sc}_original.json")
                sim_db = _build_sim_lookup_for_reranked(top20_db, orig_r)
                up = assets_root / "qfes" / f"{db}__f5_cap_utility__k7.json"
                util_db = load_json(up) if up.exists() else None
                ref_pol = "a3_joint_qfes_adaptive" if util_db is not None else "a1_query_relevance_adaptive"
                _, ref_dev_diag = build_adaptive_ext_payload(
                    self.splits["dev300"], orig_r, policy=ref_pol, params=frozen_params,
                    sim_lookup=sim_db, qfes_cap_utility=util_db, prompt_counter=prompt_counter,
                )
                db_params = {**frozen_params, "frozen_mean_target_prompt_tokens": int(round(ref_dev_diag["mean_full_prompt_tokens"]))}
                for pol in task["config"]["policies"]:
                    if pol == "a3_joint_qfes_adaptive" and util_db is None:
                        continue  # P0-4: never fabricate A3 without real QFES utility!
                    ext_p, diag_p = build_adaptive_ext_payload(
                        self.splits["test2990"], orig_r, policy=pol, params=db_params,
                        sim_lookup=sim_db, qfes_cap_utility=util_db, prompt_counter=prompt_counter,
                    )
                    diag_p["calibration_policy_used"] = calib_pol
                    diag_p["reference_control_policy_used"] = ref_pol
                    diag_p["qfes_utility_sha256"] = sha256_file(up) if up.exists() else None
                    atomic_write_json(a_out / f"{db}__{pol}.json", ext_p, indent=1, sort_keys=False)
                    atomic_write_json(a_out / f"{db}__{pol}__diag.json", diag_p)
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=(time.monotonic() - t0) / 3600.0, output_validation_result=frozen_cal)

        if ttype == "fusion_gate":
            # P0-5: REAL server GPU `fusion_train` tensor invariance verification (non-zero + max_abs_diff == 0.0!)
            ok = all(Path(assets[k]).exists() for k in ("fusion_checkpoint", "fusion_prompt", "fusion_videoufo_feature_dir", "fusion_deploy_dir"))
            if not ok:
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason="SP08_P6_FUSION_ASSETS_MISSING")
            inv = run_p6_fusion_invariance_probe_server(
                visual_ext_path=assets_root / "reranked" / "chain_a_full_original.json",
                visual_sims_path=assets_root / "reranked" / "chain_a_full_cf.json",
                qfes_text_ext_path=assets_root / "qfes" / "videoufo_full__f5_qfes_joint__k7.json",
                video_feature_dir=assets["fusion_videoufo_feature_dir"],
                server_paths=self.server_paths,
                k=7,
                n_probe_videos=10,
            )
            atomic_write_json(self.runtime_root / "preflight" / "P6_FUSION_INVARIANCE_RECEIPT.json", inv)
            if not inv["passed"]:
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason=f"SP08_P6_REAL_GPU_INVARIANCE_FAILED:{inv.get('reasons')}", output_validation_result=inv)
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=(time.monotonic() - t0) / 3600.0, output_validation_result=inv)

        if ttype == "msvd_gate":
            ok = all(Path(assets[k]).exists() for k in ("msvd_checkpoint", "msvd_test_yaml", "msvd_indomain_rerank", "msvd_external_top20", "msvd_test_gt_json"))
            if not ok:
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason="SP09_P7_MSVD_ASSETS_OR_GT_MISSING")
            auth = validate_msvd_authentic_config(assets["msvd_checkpoint"], trained_budget_k=3, eval_budgets=(1, 3, 5), require_exists=True)
            if not auth["valid"]:
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason=auth["reason"])
            msvd_gt = self._get_msvd_refs()
            if len(msvd_gt) < 670:
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason=f"SP09_MSVD_GT_COVERAGE_INCOMPLETE:{len(msvd_gt)}<670")
            # Guard against accidental MSR-VTT mixup (MSR-VTT IDs look like video7010.mp4, never YouTube MSVD clip IDs)
            if any("MSRVTT" in str(k) for k in list(msvd_gt.keys())[:20]):
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason="SP09_MSVD_GT_CONTAMINATED_WITH_MSRVTT_IDS")
            prompt_counter = self._get_prompt_counter()
            g = load_json(self.runtime_root / "preflight" / "QFES_DEV300_GATE_REPORT.json")
            hp = g["frozen_hyperparams"]
            seed_a = int(self.qfes_cfg["random_seeds"]["f2a_seed"])
            seed_b = int(self.qfes_cfg["random_seeds"]["f2b_seed"])
            decomp = self._get_decompose_fn()
            msvd_scorer = self._get_msvd_xclip_scorer()
            msvd_out = assets_root / "msvd"
            msvd_out.mkdir(parents=True, exist_ok=True)
            ext_top20 = load_json(assets["msvd_external_top20"])
            extract_fn, seg_fn = load_server_original_segmenter(assets["original_simple_tokenizer_dir"])
            msvd_ext_ranked = build_all_rankings_from_top20(ext_top20, rankings=("original", "cf"), extract_nouns_fn=extract_fn, segment_fn=seg_fn)
            atomic_write_json(msvd_out / "videoufo_full__original.json", msvd_ext_ranked["original"], indent=1, sort_keys=False)
            atomic_write_json(msvd_out / "videoufo_full__cf.json", msvd_ext_ranked["cf"], indent=1, sort_keys=False)

            indom_orig = load_json(assets["msvd_indomain_rerank"])
            # Fixes G03 (P1): lock 670 unique keys, pass pool_clip_ids for same-source downweighting,
            # and NEVER report `msvd_real_qfes_ready=True` if ANY query key was missing from X-CLIP!
            arms_written: list[str] = []
            arms_missing_xclip: list[dict[str, Any]] = []
            for db, base_orig, base_top20 in [
                ("msvd_orig", indom_orig, None),
                ("videoufo_full", msvd_ext_ranked["original"], ext_top20),
            ]:
                if len(base_orig) != 670:
                    return TaskOutcome(
                        status=STATE_BLOCKED_BY_ASSET,
                        reason=f"SP09_MSVD_EXPECTED_670_QUERIES_GOT_{len(base_orig)}_IN_{db}",
                    )
                for k in (3, 5):
                    # Always build genuine f2a_random_span_seedA; ONLY build f5_qfes_joint if REAL MSVD X-CLIP scorer covers ALL 670 keys!
                    for m in ("f2a_random_span_seedA", "f5_qfes_joint"):
                        if m == "f5_qfes_joint" and msvd_scorer is None:
                            continue  # NEVER silently substitute f3_consensus_only!
                        ext_m: dict[str, list[Any]] = {}
                        missing_q_keys: list[str] = []
                        for qi, qid in enumerate(sorted(base_orig.keys()), 1):
                            if qi == 1 or qi % 100 == 0 or qi == len(base_orig):
                                _write_heartbeat(
                                    self.runtime_root,
                                    f"MSVD_GATE:{db}:{m}:k{k}",
                                    tid,
                                    samples_done=qi,
                                    total_samples=len(base_orig),
                                    last_image_id=qid,
                                )
                            ok_caps = [str(c) for c in base_orig[qid][0][:k]]
                            if base_top20 is not None:
                                p_caps = [str(e["caption"]) for e in base_top20[qid][:20]]
                                p_cids = [list(e.get("clip_ids", [])) for e in base_top20[qid][:20]]
                            else:
                                p_caps = [str(c) for c in base_orig[qid][0][:20]]
                                p_cids = [list(c) for c in base_orig[qid][2][:20]] if len(base_orig[qid]) >= 3 else None
                            q_fn = None
                            if m == "f5_qfes_joint":
                                if not msvd_scorer.has_query_key(qid):
                                    missing_q_keys.append(qid)
                                    continue
                                q_fn = msvd_scorer.make_query_scorer(qid)
                            rec = apply_qfes_method_to_query(
                                query_id=qid, pool_top20_captions=p_caps, original_topk_captions=ok_caps,
                                method=m, deletion_ratio=float(hp["deletion_ratio"]), alpha=float(hp["alpha"]),
                                seed_a=seed_a, seed_b=seed_b, decompose_fn=decomp, pool_clip_ids=p_cids,
                                query_text_sim_fn=q_fn, prompt_counter=prompt_counter,
                            )
                            ext_m[qid] = [rec["filtered_captions"], base_orig[qid][1][: len(rec["filtered_captions"])], base_orig[qid][2][: len(rec["filtered_captions"])]]
                        if missing_q_keys:
                            arms_missing_xclip.append({"db": db, "method": m, "k": k, "n_missing": len(missing_q_keys), "sample_missing": missing_q_keys[:5]})
                        else:
                            out_name = f"{db}__{m}__k{k}.json"
                            atomic_write_json(msvd_out / out_name, ext_m, indent=1, sort_keys=False)
                            arms_written.append(out_name)
            real_qfes_ready = (msvd_scorer is not None) and (len(arms_missing_xclip) == 0)
            if msvd_scorer is not None and arms_missing_xclip:
                return TaskOutcome(
                    status=STATE_BLOCKED_BY_ASSET,
                    reason=f"SP09_MSVD_XCLIP_INCOMPLETE_KEY_COVERAGE:{arms_missing_xclip}",
                    output_validation_result={**auth, "msvd_real_qfes_ready": False, "arms_written": arms_written, "arms_missing_xclip": arms_missing_xclip},
                )
            return TaskOutcome(
                status=STATE_COMPLETE_VERIFIED,
                actual_cpu_hours=(time.monotonic() - t0) / 3600.0,
                output_validation_result={**auth, "msvd_real_qfes_ready": real_qfes_ready, "arms_written": arms_written},
            )

        if ttype == "vidhalluc_gate":
            ok = all(Path(assets[k]).exists() for k in ("vidhalluc_ach_mcq_json", "vidhalluc_base_manifest", "mistral_model_path", "qwen35_9b_model_path"))
            if not ok:
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason="SP10_P9_VIDHALLUC_ASSETS_MISSING")
            prompt_counter = self._get_prompt_counter()
            base_man = load_json(assets["vidhalluc_base_manifest"])
            decomp = self._get_decompose_fn()
            seed_a = int(self.qfes_cfg["random_seeds"]["f2a_seed"])
            seed_b = int(self.qfes_cfg["random_seeds"]["f2b_seed"])
            g = load_json(self.runtime_root / "preflight" / "QFES_DEV300_GATE_REPORT.json")
            hp = g["frozen_hyperparams"]
            # Fixes G14 (P1): NEVER silently fall back to hardcoded .20/.25 when P5 calibration receipt is missing!
            p5_cal_p = assets_root / "adaptive" / "P5_DEV300_CALIBRATION_RECEIPT.json"
            p5_cal_loaded = load_json(p5_cal_p) if p5_cal_p.exists() else None
            p5_params = dict(p5_cal_loaded["params"]) if (isinstance(p5_cal_loaded, Mapping) and "params" in p5_cal_loaded) else None
            vh_scorer = self._get_vidhalluc_xclip_scorer()

            # Fixes G06 (P1): explicit item_id -> query_clip lookup so X-CLIP resolves 600/600 items (not 0/600!)
            item_to_clip: dict[str, str] = {}
            missing_clip_items: list[str] = []
            for it in base_man.get("items", []):
                iid = str(it["question_id"])
                clip = str(it.get("query_clip", "")).strip()
                if clip:
                    item_to_clip[iid] = clip
                else:
                    missing_clip_items.append(iid)

            # P0-4 + G06 + G14: NEVER substitute f3_consensus_only or uncalibrated defaults!
            available_arms = ["f2a_random_span"]
            missing_xclip_clips: list[str] = []
            if vh_scorer is not None:
                if missing_clip_items:
                    return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason=f"SP10_P9_MISSING_QUERY_CLIP_FIELD:{len(missing_clip_items)}")
                missing_xclip_clips = sorted({c for c in item_to_clip.values() if not vh_scorer.has_query_key(c)})
                if missing_xclip_clips:
                    return TaskOutcome(
                        status=STATE_BLOCKED_BY_ASSET,
                        reason=f"SP10_P9_XCLIP_CLIP_KEY_COVERAGE_INCOMPLETE:missing={len(missing_xclip_clips)},sample={missing_xclip_clips[:5]}",
                    )
                available_arms.append("f5_qfes_span")
                if p5_params is not None:
                    available_arms.append("a3_joint_adaptive")

            def _p9_genuine_filter(qid: str, caps: list[str], arm: str) -> list[str]:
                if arm == "f2a_random_span":
                    rec = apply_qfes_method_to_query(
                        qid, caps, caps, method="f2a_random_span_seedA", deletion_ratio=float(hp["deletion_ratio"]),
                        alpha=float(hp["alpha"]), seed_a=seed_a, seed_b=seed_b, decompose_fn=decomp, prompt_counter=prompt_counter,
                    )
                    return rec["filtered_captions"]
                assert vh_scorer is not None
                clip_key = item_to_clip[qid]
                q_fn = vh_scorer.make_query_scorer(clip_key)
                rec = apply_qfes_method_to_query(
                    qid, caps, caps, method="f5_qfes_joint", deletion_ratio=float(hp["deletion_ratio"]),
                    alpha=float(hp["alpha"]), seed_a=seed_a, seed_b=seed_b, decompose_fn=decomp,
                    query_text_sim_fn=q_fn, prompt_counter=prompt_counter,
                )
                if arm == "f5_qfes_span":
                    return rec["filtered_captions"]
                if arm == "a3_joint_adaptive":
                    assert p5_params is not None
                    cap_sims = q_fn(caps)
                    cap_utils = [
                        float(sum(v["joint_qfes_score"] for v in tr["span_scores"].values()) / len(tr["span_scores"])) if tr["span_scores"] else 0.0
                        for tr in rec["traces"]
                    ]
                    k_sel = select_k_a3_joint_qfes(
                        caps, cap_sims, cap_utils,
                        abstain_sim_threshold=float(p5_params["a1_abstain_sim"]),
                        joint_stop_threshold=float(p5_params["a3_joint_stop"]),
                    )
                    return list(caps[:k_sel])
                raise ValueError(f"Unsupported P9 arm: {arm}")

            p9_manifest_path = assets_root / "p9" / "p9_vidhalluc_qfes_manifest.json"
            build_p9_vidhalluc_qfes_manifest(
                base_man,
                _p9_genuine_filter,
                arms=available_arms,
                method_authenticity_meta={
                    "real_vidhalluc_xclip_scorer_used": vh_scorer is not None,
                    "available_genuine_arms": available_arms,
                    "n_item_to_clip_mapped": len(item_to_clip),
                    "p5_calibration_receipt_used": p5_params is not None,
                    "p5_calibration_receipt_sha256": sha256_file(p5_cal_p) if p5_cal_p.exists() else None,
                    "source_v3_clean_jsonl": base_man.get("source_manifest_path"),
                },
                out_path=p9_manifest_path,
            )
            # Fixes G07 (P1): immediately export v3_clean JSONL when source_manifest_path is available
            v3_clean_src = base_man.get("source_manifest_path") or assets.get("vidhalluc_source_v3_clean_jsonl")
            v3_clean_jsonl_out: str | None = None
            if v3_clean_src and Path(v3_clean_src).exists():
                from uarcap_v3_offline_tools.p9_vidhalluc.recover_shared600 import export_p9_arms_to_v3_clean_jsonl

                exported = export_p9_arms_to_v3_clean_jsonl(
                    p9_manifest_path, v3_clean_src, assets_root / "p9" / "p9_vidhalluc_v3_clean_arms.jsonl"
                )
                v3_clean_jsonl_out = exported["out_jsonl"]
            return TaskOutcome(
                status=STATE_COMPLETE_VERIFIED,
                output_validation_result={
                    "available_genuine_arms": available_arms,
                    "n_item_to_clip_mapped": len(item_to_clip),
                    "v3_clean_exported_jsonl": v3_clean_jsonl_out,
                },
            )

        if ttype == "prep_nested_chain":
            cid = str(task["config"]["chain_id"])
            cseed = str(task["config"]["chain_seed"])
            m_dir = Path(assets["videoufo_manifests_dir"])
            rows = load_videoufo_metadata_rows(assets["videoufo_csv"])
            chain_dir = assets_root / "manifests" / cid
            scale_to_int = {"10k": 10000, "50k": 50000, "100k": 100000, "250k": 250000, "500k": 500000, "full": None}
            levels = [scale_to_int[s] for s in task["config"]["scales"]]
            generate_nested_chain(rows, chain_id=cid, chain_seed=cseed, levels=levels, out_dir=chain_dir, source_csv_label=str(assets["videoufo_csv"]))
            scale_map = {s: chain_dir / f"clips_{cid}_{s}.tsv" for s in task["config"]["scales"]}
            run_server_xclip_nested_retrieval(
                csv_path=assets["videoufo_csv"], emb_path=assets["videoufo_text_emb_fp16"],
                qemb_path=assets["msrvtt_query_video_emb_fp16"], qimg_path=assets["msrvtt_query_imgfeat_fp16"],
                qids_path=assets["msrvtt_query_ids_txt"], xclip_dir=assets["xclip_repo_dir"], xclip_ckpt=assets["xclip_checkpoint"],
                full_manifest_path=m_dir / "clips_full.tsv", scale_manifest_paths=scale_map, out_dir=assets_root / "retrieval", output_prefix=cid,
            )
            extract_fn, seg_fn = load_server_original_segmenter(assets["original_simple_tokenizer_dir"])
            for sc in task["config"]["scales"]:
                top20 = load_json(assets_root / "retrieval" / f"{cid}_{sc}_top20.json")
                ranked = build_all_rankings_from_top20(top20, rankings=("original",), extract_nouns_fn=extract_fn, segment_fn=seg_fn)
                atomic_write_json(assets_root / "reranked" / f"{cid}_{sc}_original.json", ranked["original"], indent=1, sort_keys=False)
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=(time.monotonic() - t0) / 3600.0)

        if ttype == "prep_p8a":
            p8a_out = assets_root / "p8a"
            p8a_out.mkdir(parents=True, exist_ok=True)
            decomp = self._get_decompose_fn()
            seed_a = int(self.qfes_cfg["random_seeds"]["f2a_seed"])
            seed_b = int(self.qfes_cfg["random_seeds"]["f2b_seed"])
            g_path = self.runtime_root / "preflight" / "QFES_DEV300_GATE_REPORT.json"
            qfes_hp = load_json(g_path)["frozen_hyperparams"] if (g_path.exists() and load_json(g_path).get("p2_formal_authorized")) else None
            # Fixes H03 (P1): use real Vicuna prompt counter consistently inside P8A covariate balancing!
            prompt_counter = self._get_prompt_counter()
            built_packs: list[str] = []
            deferred_qfes_packs: list[str] = []

            for db in task["config"]["databases"]:
                if db == "msrvtt_orig":
                    raw_p = Path(assets["msrvtt_raw_top20_sim"])
                    if not raw_p.exists():
                        continue
                    top20 = normalize_msrvtt_raw_top20_to_entries(load_json(raw_p))
                else:
                    top20 = load_json(assets_root / "retrieval" / f"chain_a_{db.replace('videoufo_', '')}_top20.json")
                for k in task["config"]["budgets"]:
                    for arm in task["config"]["arms"]:
                        if arm == "qfes_matched_low_red" and qfes_hp is None:
                            # Fixes H02 (P1): record explicitly deferred QFES packs rather than silently omitting them!
                            deferred_qfes_packs.append(f"{db}__{arm}__k{k}.json")
                            continue
                        ext_a = {}
                        scorer = self._get_xclip_scorer() if arm == "qfes_matched_low_red" else None
                        for qi, qid in enumerate(self.splits["test2990"], 1):
                            if qi == 1 or qi % 250 == 0 or qi == len(self.splits["test2990"]):
                                _write_heartbeat(
                                    self.runtime_root,
                                    f"PREP_P8A:{db}:{arm}:k{k}",
                                    tid,
                                    samples_done=qi,
                                    total_samples=len(self.splits["test2990"]),
                                    last_image_id=qid,
                                )
                            sub = build_p8a_relevance_redundancy_subset(
                                top20[qid], k=k, mode=arm, token_count_fn=prompt_counter.count_text_tokens
                            )
                            caps_out = sub["captions"]
                            if arm == "qfes_matched_low_red":
                                assert scorer is not None and qfes_hp is not None
                                p_caps = [str(e["caption"]) for e in top20[qid][:20]]
                                p_cids = [list(e.get("clip_ids", [])) for e in top20[qid][:20]]
                                qrec = apply_qfes_method_to_query(
                                    qid, p_caps, caps_out, method="f5_qfes_joint",
                                    deletion_ratio=float(qfes_hp["deletion_ratio"]), alpha=float(qfes_hp["alpha"]),
                                    seed_a=seed_a, seed_b=seed_b, decompose_fn=decomp, pool_clip_ids=p_cids,
                                    query_text_sim_fn=scorer.make_query_scorer(qid), prompt_counter=prompt_counter,
                                )
                                caps_out = qrec["filtered_captions"]
                            ext_a[qid] = [caps_out, sub["scores"][: len(caps_out)], sub["clip_ids"][: len(caps_out)]]
                        pack_name = f"{db}__{arm}__k{k}.json"
                        atomic_write_json(p8a_out / pack_name, ext_a, indent=1, sort_keys=False)
                        built_packs.append(pack_name)
            p8a_receipt = {
                "schema": "uarcap_v3.p8a_prep_receipt.v1",
                "generated_utc": utc_now_iso(),
                "tokenizer_provenance": prompt_counter.tokenizer_provenance,
                "qfes_gate_authorized_at_prep": qfes_hp is not None,
                "built_packs": built_packs,
                "deferred_qfes_packs": deferred_qfes_packs,
            }
            atomic_write_json(p8a_out / "P8A_PREP_RECEIPT.json", p8a_receipt)
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_cpu_hours=(time.monotonic() - t0) / 3600.0, output_validation_result=p8a_receipt)

        if ttype == "prep_p8b":
            p8b_out = assets_root / "p8b"
            p8b_out.mkdir(parents=True, exist_ok=True)
            # Fixes H03 (P1): pass real Vicuna prompt counter into P8B covariate balance audit!
            prompt_counter = self._get_prompt_counter()
            for db in task["config"]["databases"]:
                if db == "msrvtt_orig":
                    raw_p = Path(assets["msrvtt_raw_top20_sim"])
                    if not raw_p.exists():
                        continue
                    top20 = normalize_msrvtt_raw_top20_to_entries(load_json(raw_p))
                else:
                    top20 = load_json(assets_root / "retrieval" / f"chain_a_{db.replace('videoufo_', '')}_top20.json")
                res = build_p8b_four_state_conflict_packs(
                    top20, k=int(task["config"]["k"]), token_count_fn=prompt_counter.count_text_tokens
                )
                audit_doc = {k: v for k, v in res.items() if k != "ext_by_state"}
                audit_doc["tokenizer_provenance"] = prompt_counter.tokenizer_provenance
                atomic_write_json(p8b_out / f"{db}__audit.json", audit_doc)
                for st, payload in res["ext_by_state"].items():
                    atomic_write_json(p8b_out / f"{db}__{st}__k{task['config']['k']}.json", payload, indent=1, sort_keys=False)
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_cpu_hours=(time.monotonic() - t0) / 3600.0)

        if ttype == "eval_2990":
            ext_p = self._resolve_ext_path_for_eval(task)
            k = int(task["config"]["k"])
            if k > 0 and not ext_p.exists():
                if task.get("phase") == "P5" and task.get("config", {}).get("adaptive_policy") == "a3_joint_qfes_adaptive":
                    mat = self._materialize_p5_a3_asset_if_ready(str(task["config"]["database"]))
                    if mat is not None:
                        ext_p = mat
            if k > 0 and not ext_p.exists():
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason=f"EVIDENCE_PACK_NOT_BUILT_OR_BLOCKED:{ext_p.name}")
            prompt_ov = (self.configs_dir / "prompts" / task["config"]["prompt"]) if task["config"].get("prompt") else None
            res = run_textonly_eval_server(
                task_id=tid, ext_path=ext_p, out_dir=self.runtime_root / "runs" / tid, k=k,
                server_paths=self.server_paths, expected_ids=self.splits["test2990_set"], ordered_ids=self.splits["test2990"],
                prompt_override_path=prompt_ov, shard_resume_enabled=self._shard_resume_authorized,
                registry=self.registry, refs_by_id=refs, split_id_lists=split_lists,
                heartbeat_fn=self._make_sample_heartbeat_fn(tid),
            )
            require_split_cider_x100(res, "test2990")
            st = STATE_SKIPPED_VALIDATED if res["status"] == "SKIPPED_VALIDATED" else STATE_COMPLETE_VERIFIED
            return TaskOutcome(status=st, actual_gpu_hours=float(res["elapsed_h"]), output_validation_result=res.get("validation"))

        if ttype == "eval_fusion_2990":
            cfg = task["config"]
            db, k, m = str(cfg["database"]), int(cfg["k"]), str(cfg["filter_method"])
            vis_ext = Path(assets["msrvtt_reranked_rouge"]) if db == "msrvtt_orig" else (assets_root / "reranked" / f"chain_a_{db.replace('videoufo_', '')}_original.json")
            vis_sims = Path(assets["msrvtt_raw_top20_sim"]) if db == "msrvtt_orig" else (assets_root / "reranked" / f"chain_a_{db.replace('videoufo_', '')}_cf.json")
            txt_ext = vis_ext if m == "original" else (assets_root / "qfes" / f"{db}__{m}__k{k}.json")
            res = run_decoupled_fusion_eval_server(
                task_id=tid, visual_ext_path=vis_ext, visual_sims_path=vis_sims, text_ext_path=txt_ext,
                out_dir=self.runtime_root / "runs" / tid, k=k, dataset_name="msrvtt", server_paths=self.server_paths,
                expected_ids=self.splits["test2990_set"], ordered_ids=self.splits["test2990"],
                refs_by_id=refs, split_id_lists=split_lists, heartbeat_fn=self._make_sample_heartbeat_fn(tid),
            )
            require_split_cider_x100(res, "test2990")
            st = STATE_SKIPPED_VALIDATED if res["status"] == "SKIPPED_VALIDATED" else STATE_COMPLETE_VERIFIED
            return TaskOutcome(status=st, actual_gpu_hours=float(res["elapsed_h"]), output_validation_result=res.get("validation"))

        if ttype == "eval_msvd_670":
            cfg = task["config"]
            db, k, m = str(cfg["database"]), int(cfg["k"]), str(cfg["filter_method"])
            msvd_out = assets_root / "msvd"
            if db == "msvd_orig":
                _filtered_msvd = msvd_out / "msvd_orig__original.json"
                vis_ext = _filtered_msvd if _filtered_msvd.is_file() else Path(assets["msvd_indomain_rerank"])
            else:
                vis_ext = msvd_out / "videoufo_full__original.json"
            vis_sims = vis_ext if db == "msvd_orig" else (msvd_out / "videoufo_full__cf.json")
            txt_ext = vis_ext if m == "original" else (msvd_out / f"{db}__{m}__k{k}.json")
            if not txt_ext.exists():
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason=f"SP09_MSVD_XCLIP_QUERY_SCORER_MISSING_FOR_REAL_QFES:{txt_ext.name}")
            ids670 = sorted(load_json(vis_ext).keys())
            if len(ids670) != 670:
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason=f"SP09_MSVD_EXPECTED_670_UNIQUE_IDS_GOT_{len(ids670)}")
            res = run_decoupled_fusion_eval_server(
                task_id=tid, visual_ext_path=vis_ext, visual_sims_path=vis_sims, text_ext_path=txt_ext,
                out_dir=self.runtime_root / "runs" / tid, k=k, dataset_name="msvd", server_paths=self.server_paths,
                expected_ids=set(ids670), ordered_ids=ids670,
                refs_by_id=self._get_msvd_refs(), split_id_lists={"test670": ids670},
                heartbeat_fn=self._make_sample_heartbeat_fn(tid),
            )
            require_split_cider_x100(res, "test670")
            st = STATE_SKIPPED_VALIDATED if res["status"] == "SKIPPED_VALIDATED" else STATE_COMPLETE_VERIFIED
            return TaskOutcome(status=st, actual_gpu_hours=float(res["elapsed_h"]), output_validation_result=res.get("validation"))

        if ttype == "eval_vidhalluc":
            cfg = task["config"]
            arm = str(cfg["evidence_arm"])
            mk = str(cfg["model_key"])
            man_p = assets_root / "p9" / "p9_vidhalluc_qfes_manifest.json"
            if not man_p.exists():
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason="SP10_P9_MANIFEST_MISSING")
            man = load_json(man_p)
            if arm not in man.get("arms", []):
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason=f"SP10_VIDHALLUC_XCLIP_QUERY_SCORER_MISSING_FOR_TRUE_QFES_AND_A3:{arm}")
            # Fixes G07 (P1): when running production v3_clean runner, supply exported per-line JSONL manifest
            # (never pass multi-line wrapper JSON which raises JSONDecodeError!).
            script_key = "v3_mistral_script" if mk in {"mistral", "mistral24b"} else "v3_qwen_script"
            runner_script = Path(assets[script_key])
            effective_manifest_path = man_p
            if detect_vidhalluc_runner_cli(runner_script) == "v3_clean_out_dir_conditions":
                exported_jsonl = assets_root / "p9" / "p9_vidhalluc_v3_clean_arms.jsonl"
                if not exported_jsonl.exists():
                    src_jsonl = (man.get("method_authenticity") or {}).get("source_v3_clean_jsonl") or assets.get("vidhalluc_source_v3_clean_jsonl")
                    if not src_jsonl or not Path(src_jsonl).exists():
                        return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason="SP10_P9_V3_CLEAN_JSONL_SOURCE_MISSING_FOR_EXPORT")
                    from uarcap_v3_offline_tools.p9_vidhalluc.recover_shared600 import export_p9_arms_to_v3_clean_jsonl

                    export_p9_arms_to_v3_clean_jsonl(man_p, src_jsonl, exported_jsonl)
                effective_manifest_path = exported_jsonl

            res = run_vidhalluc_eval_server(
                task_id=tid, model_key=mk, evidence_arm=arm,
                manifest_path=effective_manifest_path, out_dir=self.runtime_root / "runs" / tid, server_paths=self.server_paths,
            )
            if res["status"] == "BLOCKED_BY_ASSET":
                return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason=res.get("reason"))
            st = STATE_SKIPPED_VALIDATED if res["status"] == "SKIPPED_VALIDATED" else STATE_COMPLETE_VERIFIED
            return TaskOutcome(status=st, actual_gpu_hours=float(res["elapsed_h"]), output_validation_result=res.get("receipt"))

        if ttype == "milestone_delivery":
            stage = str(task["config"]["stage"])
            dag_live = load_json(self.runtime_root / "TASK_DAG_LIVE.json")
            # P1-1: Refresh real unified statistics & figures BEFORE packaging milestone delivery!
            collect_and_analyze_v3_results(self.runtime_root, dag_live, repo_root=self.repo_root)
            res = package_milestone_delivery(
                stage_name=stage, runtime_root=self.runtime_root,
                delivery_root=self.repo_root / "research" / "uarcap_query_guided_selection" / "deliveries",
                dag_state_path=self.runtime_root / "TASK_DAG_LIVE.json",
                results_branch=self.proto_cfg["delivery"]["results_branch"],
                repo_dir=self.repo_root, push_to_git=self.push_to_git,
            )
            return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_cpu_hours=(time.monotonic() - t0) / 3600.0, output_validation_result=res["safety_audit"])

        if ttype == "final_report":
            dag_live = load_json(self.runtime_root / "TASK_DAG_LIVE.json")
            # Fixes J11 (P2): detect whether any non-FINAL tasks are still non-terminal and label report status honestly!
            non_terminal = [
                t["task_id"]
                for t in dag_live.get("tasks", [])
                if t.get("task_type") != "final_report"
                and t.get("state") in {STATE_PENDING, STATE_READY, STATE_RUNNING}
            ]
            report_completeness = "INTERIM_NON_TERMINAL" if non_terminal else "TERMINAL_COMPLETE"
            # P1-1: Full unified statistical suite + real figures + real summary report (ZERO empty dicts/None!)
            analysis_res = collect_and_analyze_v3_results(self.runtime_root, dag_live, repo_root=self.repo_root)
            return TaskOutcome(
                status=STATE_COMPLETE_VERIFIED,
                actual_cpu_hours=(time.monotonic() - t0) / 3600.0,
                output_validation_result={
                    "report_completeness": report_completeness,
                    "n_non_terminal_tasks": len(non_terminal),
                    "figures_generated": analysis_res["figures_generated"],
                    "stats_report_path": analysis_res["stats_report_path"],
                },
            )

        return TaskOutcome(status=STATE_FAILED, retryable=False, reason=f"UNSUPPORTED_TASK_TYPE:{ttype}")


@contextlib.contextmanager
def acquire_worker_singleton_lock(runtime_root: Path) -> Iterator[bool]:
    """Acquire exclusive non-blocking worker singleton lock inside server_runner itself (P0-8).

    Guarantees NO second worker can recover RUNNING tasks, overwrite worker.pid, mutate
    TASK_DAG_LIVE.json, or start GPU inference — regardless of launch entrypoint (manual CLI,
    run_task_worker.sh, start_v3_research.sh, systemd, or Watchdog).
    """
    lock_path = Path(runtime_root) / "v3_worker_singleton.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Cross-platform lock: fcntl.flock on POSIX, msvcrt.locking on Windows
    fh = open(lock_path, "a+", encoding="utf-8")
    acquired = False
    try:
        try:
            import fcntl  # type: ignore

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except BlockingIOError:
                acquired = False
        except ImportError:
            try:
                import msvcrt  # type: ignore

                fh.seek(0)
                if fh.tell() == 0 and lock_path.stat().st_size == 0:
                    fh.write(" ")
                    fh.flush()
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                except OSError:
                    acquired = False
            except Exception:
                acquired = True
        yield acquired
    finally:
        if acquired:
            try:
                import fcntl  # type: ignore

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except ImportError:
                try:
                    import msvcrt  # type: ignore

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except Exception:
                    pass
            except Exception:
                pass
        fh.close()


def _maintenance_lease_currently_held(runtime_root: Path) -> bool:
    """Check whether deployment/rollback currently holds maintenance_handoff.lock (P0-3)."""
    lp = Path(runtime_root) / "maintenance_handoff.lock"
    if not lp.exists():
        return False
    fh = open(lp, "a+", encoding="utf-8")
    try:
        try:
            import fcntl  # type: ignore

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return False
            except BlockingIOError:
                return True
        except ImportError:
            return False
    finally:
        fh.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UARCap V3.0 Autonomous Research Orchestrator")
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--mode", choices=["server", "mock_dry_run"], default="server")
    parser.add_argument("--push-to-git", action="store_true")
    parser.add_argument("--min-disk-free-gb", type=float, default=50.0)
    parser.add_argument("--policy-file", default=None, help="Optional explicit selective execution policy JSON")
    args = parser.parse_args(argv)

    rt = Path(args.runtime_root)
    rt.mkdir(parents=True, exist_ok=True)

    # P0-8 & P0-3: Acquire exclusive singleton lock FIRST — NEVER write worker.pid or touch DAG if held!
    with acquire_worker_singleton_lock(rt) as got_singleton:
        if not got_singleton:
            return 0
        if _maintenance_lease_currently_held(rt) or read_maintenance_window(rt) is not None or (rt / ROLLBACK_HOLD_FILENAME).is_file():
            _write_heartbeat(rt, "MAINTENANCE_HOLD", None)
            return 0

        dag_live = rt / "TASK_DAG_LIVE.json"
        if not dag_live.exists():
            docs = write_all_v3_frozen_artifacts(rt / "frozen_snapshot", repo_root=args.repo_root)
            atomic_write_json(dag_live, docs["TASK_DAG.json"])

        active_policy_path = discover_active_policy_path(rt, explicit_policy_path=args.policy_file)
        orch = V3DAGOrchestrator(
            dag_live,
            rt / "DAG_EVENTS.jsonl",
            min_disk_free_gb=args.min_disk_free_gb,
            runtime_root=rt,
            execution_policy_path=active_policy_path,
        )
        if read_research_hold(rt) is not None and orch.next_ready_task() is None:
            _write_heartbeat(rt, "RESEARCH_HOLD", None)
            return 0

        (rt / "worker.pid").write_text(str(os.getpid()) + "\n", encoding="utf-8")
        disp = V3TaskDispatcher(runtime_root=rt, repo_root=args.repo_root, mode=args.mode, push_to_git=args.push_to_git)
        summary = orch.run_until_complete(disp.execute_task)
        if summary.get("verdict") in AUTHORIZED_TERMINAL_VERDICTS:
            _write_heartbeat(rt, "RESEARCH_HOLD", None)
        elif summary.get("verdict") == VERDICT_DRAINED_FOR_MAINTENANCE:
            _write_heartbeat(rt, "DRAINED_FOR_MAINTENANCE", None)
        atomic_write_json(rt / "FINAL_ORCHESTRATOR_SUMMARY.json", summary)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
