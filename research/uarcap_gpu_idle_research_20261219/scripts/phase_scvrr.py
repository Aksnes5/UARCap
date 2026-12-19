#!/usr/bin/env python3
"""Priority 3: Real GPU small-scale SC-VRR / lightweight retriever training, gradient, convergence,
and exact checkpoint-resume verification on legal train_512-internal data only.

Uses real X-CLIP q/I train_split1683 features for source-disjoint train_512 pool/query subsets
(128 pool + 128 query canonical videos) and real X-CLIP text embeddings computed on GPU from
train_512 reference captions. Teacher signal is an exploratory IDF-weighted lexical affinity over
train_512 references (NOT a formal Phase1/Phase2 teacher; no external 1.09M pool; no sealed test).
LLM backward stays strictly 0; retriever backward is ledger-accounted.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import idle_common as C  # noqa: E402

from uarcap_next_gen.cohort_builder import (  # noqa: E402
    extract_source_isolated_splits,
    select_canonical_one_video_per_source,
)
from uarcap_next_gen.protocol_lock import assert_not_sealed_video_ids  # noqa: E402
from uarcap_next_gen.server_loaders import load_real_xclip_model, safe_torch_load  # noqa: E402
from uarcap_next_gen.u_idf_scorer import TrainingCorpusIDF  # noqa: E402
from uarcap_sc_vrr.xclip_features import (  # noqa: E402
    ChunkedHubnessCalibrator,
    XCLIPMultiAspectFeatureStore,
)
from uarcap_sc_vrr.sc_vrr_model import (  # noqa: E402
    SC_VRR_ARM_SPECS,
    SCVRRRetrieverTorch,
)

REPORT = C.REPORTS / "PRIORITY3_SCVRR_REAL_GPU_TRAINING_RESUME_REPORT.json"
CKPT_DIR = C.CKPT / "sc_vrr_resume_exp"
TEXT_CACHE = C.CACHE / "xclip_train512_pool_text_embeds.npz"


def _vram() -> float:
    return C.vram_gib()


def prepare_legal_data(scope_cfg: Mapping[str, Any], ledger: Any, phase: str) -> dict[str, Any]:
    feat = scope_cfg["features"]
    ids = [ln.strip() for ln in Path(feat["ids_train_split1683_path"]).read_text().splitlines() if ln.strip()]
    split_manifest = C.read_json(feat["source_split_manifest_path"], {})
    splits = extract_source_isolated_splits(split_manifest, ids)
    refs = C.read_json(feat["references_json_path"], {})
    train_vids = sorted(splits["train_512_vids"])
    assert_not_sealed_video_ids(train_vids, context="scvrr_train512")
    # Canonical one video per source, then split into source-disjoint pool / query subsets
    canon = select_canonical_one_video_per_source(train_vids, splits["video_to_source"], n_sources=None, salt="GPU_IDLE_SCVRR_20261219")
    canon_vids = [v for v, _ in canon]
    pool_vids = canon_vids[:128]
    query_vids = canon_vids[128:256]
    if set(splits["video_to_source"][v] for v in pool_vids) & set(splits["video_to_source"][v] for v in query_vids):
        raise RuntimeError("POOL_QUERY_SOURCE_LEAK")
    pool_captions = []
    for v in pool_vids:
        cap = ""
        for r in refs[v]:
            rr = " ".join(str(r).splitlines()).strip()
            if rr:
                cap = rr
                break
        if not cap:
            raise RuntimeError(f"NO_REF_CAPTION:{v}")
        pool_captions.append(cap)
    return {
        "splits": splits,
        "ids": ids,
        "refs": refs,
        "train_vids": train_vids,
        "pool_vids": pool_vids,
        "query_vids": query_vids,
        "pool_captions": pool_captions,
        "video_to_source": splits["video_to_source"],
    }


def compute_or_load_pool_text_embeds(scope_cfg: Mapping[str, Any], data: Mapping[str, Any], ledger: Any, phase: str, device: str) -> np.ndarray:
    pool_vids = list(data["pool_vids"])
    caps = list(data["pool_captions"])
    ids_sha = C.sha256_json({"vids": pool_vids, "caps": caps, "xclip_ckpt": scope_cfg["xclip"]["checkpoint_sha256"], "schema": "xclip_text_cls_train512_pool_v1"})
    if TEXT_CACHE.exists():
        z = np.load(TEXT_CACHE, allow_pickle=True)
        meta = json.loads(str(z["meta"].item()))
        if meta.get("identity_sha256") == ids_sha:
            return np.asarray(z["embeds"], dtype=np.float32)
    if C.check_preempt_or_budget(ledger, phase, "xclip_text_load"):
        raise RuntimeError("STOP_BEFORE_XCLIP_TEXT")
    xcfg = scope_cfg["xclip"]
    xmodel = load_real_xclip_model(
        xclip_repo_dir=xcfg["repo_dir"],
        checkpoint_path=xcfg["checkpoint_path"],
        expected_sha256=xcfg["checkpoint_sha256"],
        device=device,
    )
    xdir = str(xcfg["repo_dir"])
    if xdir not in sys.path:
        sys.path.insert(0, xdir)
    import clip as xclip_clip_pkg  # type: ignore  # noqa: F401

    # Real X-CLIP text encoder tokenization + encoding in small batches
    emb_list = []
    batch = 32
    for st in range(0, len(caps), batch):
        if C.check_preempt_or_budget(ledger, phase, f"xclip_text_{st}"):
            raise RuntimeError("STOP_DURING_XCLIP_TEXT")
        toks = xclip_clip_pkg.tokenize(caps[st : st + batch], truncate=True).to(device)
        with torch.no_grad():
            e = xmodel.encode_text(toks).float()
            e = F.normalize(e, dim=-1)
        emb_list.append(e.detach().cpu().numpy().astype(np.float32))
    embeds = np.concatenate(emb_list, axis=0)
    meta = {"identity_sha256": ids_sha, "pool_vids": pool_vids, "n_captions": len(caps), "embedding_shape": list(embeds.shape), "xclip_checkpoint_sha256": xcfg["checkpoint_sha256"], "created_utc": C.utc()}
    tmp = TEXT_CACHE.with_suffix(".tmp.npz")
    np.savez(tmp, embeds=embeds, meta=np.asarray(json.dumps(meta)))
    os.replace(tmp, TEXT_CACHE)
    del xmodel
    torch.cuda.empty_cache()
    return embeds


def build_teacher_records(data: Mapping[str, Any], pool_embeds: np.ndarray, k_train: int = 5) -> list[dict[str, Any]]:
    refs = data["refs"]
    pool_vids = list(data["pool_vids"])
    query_vids = list(data["query_vids"])
    idf = TrainingCorpusIDF.fit_from_training_references(refs, data["train_vids"])
    # simple TF-IDF bag vectors over train_512 references / pool captions
    def _bow(text: str) -> dict[str, float]:
        toks = [w.lower() for w in str(text).replace("\n", " ").split() if len(w.strip(".,;:!?\"'()[]")) >= 2]
        bow: dict[str, float] = {}
        for w in toks:
            w = w.strip(".,;:!?\"'()[]")
            if w:
                bow[w] = bow.get(w, 0.0) + float(idf.word_idf.get(w, 1.0))
        return bow

    def _cos(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(v * b.get(w, 0.0) for w, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(dot / (na * nb))

    pool_bows = [_bow(c) for c in data["pool_captions"]]
    records = []
    M = len(pool_vids)
    for vid in query_vids:
        qbow = _bow(" ".join(str(r) for r in refs[vid]))
        u = np.asarray([_cos(qbow, pb) for pb in pool_bows], dtype=np.float32)
        order = np.argsort(-u, kind="stable").tolist()
        steps = []
        prefix: list[int] = []
        for t in range(min(k_train, M)):
            remaining = [i for i in range(M) if i not in set(prefix)]
            steps.append({"prefix": list(prefix), "scored_local": remaining, "teacher_u": u.copy()})
            prefix.append(int(order[t]))
        records.append({"video_id": vid, "source_id": data["video_to_source"][vid], "steps": steps, "teacher_top5": order[:k_train]})
    return records


def _train_run(
    *,
    arm: str,
    data: Mapping[str, Any],
    pool_embeds: np.ndarray,
    hub_z: np.ndarray,
    teacher_records: Sequence[Mapping[str, Any]],
    ledger: Any,
    phase: str,
    device: str,
    epochs: int,
    seed: int,
    lr: float,
    rank: int,
    k_max: int,
    resume_after_epoch: int | None = None,
    resume_ckpt_path: Path | None = None,
    save_stage1_path: Path | None = None,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    spec = SC_VRR_ARM_SPECS[arm]
    model = SCVRRRetrieverTorch(embed_dim=512, rank=int(rank), k_max=int(k_max), spec=spec).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-4)
    start_epoch = 0
    loss_history: list[float] = []
    grad_stats: list[dict[str, Any]] = []
    n_backward = 0
    if resume_ckpt_path is not None and resume_ckpt_path.exists():
        saved = safe_torch_load(resume_ckpt_path, map_location=device)
        model.load_state_dict(saved["state_dict"])
        opt.load_state_dict(saved["optimizer_state_dict"])
        if saved.get("torch_rng_state") is not None:
            torch.set_rng_state(saved["torch_rng_state"].cpu())
        if saved.get("numpy_rng_state") is not None:
            ns = saved["numpy_rng_state"]
            np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), int(ns[2]), int(ns[3]), float(ns[4])))
        start_epoch = int(saved.get("completed_epochs", 0))
        loss_history = list(saved.get("loss_history", []))
        n_backward = int(saved.get("retriever_backward_steps_completed", 0))
        grad_stats = list(saved.get("grad_stats", []))
        model.train()
        model = model.to(device)
    # feature tensors (bounded small legal train_512-internal pool)
    q_store = data["q_store"]
    pool_t = torch.as_tensor(pool_embeds, dtype=torch.float32, device=device)
    hub_t = torch.as_tensor(hub_z, dtype=torch.float32, device=device)
    M = int(pool_t.shape[0])

    def _save_ckpt(completed_epochs: int, path: Path, extra: dict[str, Any] | None = None) -> None:
        ns = np.random.get_state()
        payload = {
            "schema_version": "uarcap_gpu_idle_scvrr_resume_ckpt_v1",
            "arm_name": arm,
            "completed_epochs": int(completed_epochs),
            "total_epochs": int(epochs),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": opt.state_dict(),
            "torch_rng_state": torch.get_rng_state().cpu(),
            "numpy_rng_state": [ns[0], ns[1].tolist(), int(ns[2]), int(ns[3]), float(ns[4])],
            "loss_history": list(loss_history),
            "retriever_backward_steps_completed": int(n_backward),
            "grad_stats": list(grad_stats),
            "seed": int(seed),
            "lr": float(lr),
            **(extra or {}),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    model.train()
    for ep in range(start_epoch, int(epochs)):
        ep_losses: list[float] = []
        for qi, rec in enumerate(teacher_records):
            if C.check_preempt_or_budget(ledger, phase, f"scvrr_{arm}_ep{ep}_{qi}"):
                return {"status": "STOPPED", "completed_epochs": ep, "loss_history": loss_history, "n_backward": n_backward, "grad_stats": grad_stats, "model": model}
            q = q_store.get_query(rec["video_id"], device=device)
            teacher_steps = [
                (
                    list(st["prefix"]),
                    torch.as_tensor(st["teacher_u"], dtype=torch.float32, device=device),
                    list(st["scored_local"]),
                )
                for st in rec["steps"]
            ]
            opt.zero_grad(set_to_none=True)
            loss = model.ec_muld_listwise_loss(
                q.q_global.to(device),
                q.I_patches.to(device),
                pool_t,
                hub_t,
                teacher_steps,
            )
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"NONFINITE_LOSS:{arm}:ep{ep}:q{qi}:{loss.item()}")
            ledger.reserve_retriever_backward_step(arm_name=arm, current_vram_gib=_vram())
            tb = time.perf_counter()
            loss.backward()
            if qi == 0 and ep == start_epoch:
                finite = 0
                nonzero = 0
                total = 0
                per_param: dict[str, float] = {}
                for name, p in model.named_parameters():
                    if not p.requires_grad or p.grad is None:
                        continue
                    g = p.grad.detach()
                    total += 1
                    if torch.isfinite(g).all().item():
                        finite += 1
                    gn = float(g.norm().item())
                    per_param[name] = round(gn, 8)
                    if gn > 0.0:
                        nonzero += 1
                gs = {
                    "arm": arm,
                    "epoch": ep,
                    "query_index": qi,
                    "n_trainable_tensors_with_grad": total,
                    "n_finite_grad_tensors": finite,
                    "n_nonzero_grad_tensors": nonzero,
                    "per_param_grad_norm": per_param,
                    "loss_before_backward": round(float(loss.item()), 8),
                }
                grad_stats.append(gs)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            model.clamp_nonnegative_penalties_()
            dt_bwd = time.perf_counter() - tb
            n_backward += 1
            ledger.record_retriever_backward_completion(dt_bwd, peak_vram_gib=_vram())
            ep_losses.append(float(loss.item()))
        loss_history.append(round(float(np.mean(ep_losses)), 8))
        model.eval()
        summary_now = model.export_summary()
        model.train()
        if save_stage1_path is not None and (ep + 1) == int(resume_after_epoch):
            _save_ckpt(ep + 1, save_stage1_path, extra={"stage": "stage1_before_simulated_crash"})
            model.eval()
            return {
                "status": "STAGE1_SAVED",
                "completed_epochs": ep + 1,
                "loss_history": loss_history,
                "n_backward": int(n_backward),
                "grad_stats": grad_stats,
                "summary": model.export_summary(),
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "final_loss": loss_history[-1] if loss_history else None,
            }
    model.eval()
    # check all grads finite after training and res_down/res_up changed from init
    summary = model.export_summary()
    return {
        "status": "COMPLETE",
        "completed_epochs": int(epochs),
        "loss_history": loss_history,
        "n_backward": int(n_backward),
        "grad_stats": grad_stats,
        "summary": summary,
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "final_loss": loss_history[-1] if loss_history else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
    torch.set_num_threads(2)
    C.install_signal_handlers()
    auth, ledger = C.ensure_authorization_and_ledger()
    phase = "scvrr_real_gpu_training"
    C.update_state(phase, "STARTING", window_start_utc=ledger.snapshot().get("clock_started_utc"), wall_cap_seconds=C.WALL_CAP_SEC)
    scope_cfg = C.read_json(C.SERVER_CFG_PATH, {})
    data = prepare_legal_data(scope_cfg, ledger, phase)
    C.atomic_write_json(
        C.REPORTS / "DATA_ISOLATION_SCOPE_SCVRR_TRAIN.json",
        {
            "schema_version": "uarcap_gpu_idle_scvrr_data_scope_v1",
            "generated_utc": C.utc(),
            "status": "LEGAL_TRAIN_INTERNAL_ONLY",
            "train_512_n_videos": len(data["train_vids"]),
            "train_512_n_sources": len(set(data["splits"]["train_512_sources"])),
            "pool_vids": data["pool_vids"],
            "query_vids": data["query_vids"],
            "pool_query_sources_disjoint": True,
            "pool_vids_sha256": C.sha256_json(data["pool_vids"]),
            "query_vids_sha256": C.sha256_json(data["query_vids"]),
            "sealed_test_ids_used": False,
            "external_videoufo_pool_used": False,
            "note": "Exploratory small-scale training/gradient/convergence/checkpoint-resume verification only; teacher labels are IDF-weighted lexical affinity over train_512 references; not formal Phase1/Phase2.",
        },
    )
    try:
        with C.gpu_lock_session(phase):
            dev = args.device
            q_store = XCLIPMultiAspectFeatureStore(
                q_array=scope_cfg["features"]["q_train_split1683_path"],
                I_array=scope_cfg["features"]["I_train_split1683_path"],
                video_ids=data["ids"],
                video_to_source=data["video_to_source"],
            )
            data["q_store"] = q_store
            pool_embeds = compute_or_load_pool_text_embeds(scope_cfg, data, ledger, phase, dev)
            # legal train_512-only hubness reference bank
            canonical_train_vids = select_canonical_one_video_per_source(
                data["train_vids"], data["video_to_source"], n_sources=None, salt="GPU_IDLE_SCVRR_20261219"
            )
            ref_vids = [v for v, _ in canonical_train_vids]
            Q_ref = np.asarray(q_store.q_mmap[[q_store.vid_to_row[v] for v in ref_vids]], dtype=np.float32)
            Q_ref = Q_ref / np.maximum(np.linalg.norm(Q_ref, axis=1, keepdims=True), 1e-12)
            hb = ChunkedHubnessCalibrator(k_hub=15, chunk_size=256, device=dev).compute(
                pool_embeds,
                Q_ref,
                active_row_indices=np.arange(len(data["pool_vids"]), dtype=np.int64),
                scale_name="train512_pool128",
            )
            teacher_records = build_teacher_records(data, pool_embeds, k_train=5)
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            arms = ["sc_vrr_u_smi", "equal_param_global_adapter_wres0"]
            epochs = 3
            seed = 20261219
            lr = 1e-3
            rank = 32
            k_max = 5
            arm_results: dict[str, Any] = {}
            C.update_state(phase, "RUNNING_SCVRR_TRAINING", progress="starting", items_total=len(arms))
            for arm in arms:
                if C.check_preempt_or_budget(ledger, phase, f"scvrr_arm_{arm}"):
                    break
                C.update_state(phase, "RUNNING_SCVRR_TRAINING", progress=f"arm={arm} reference_run")
                ref_run = _train_run(
                    arm=arm, data=data, pool_embeds=pool_embeds, hub_z=hb.hubness_z, teacher_records=teacher_records,
                    ledger=ledger, phase=phase, device=dev, epochs=epochs, seed=seed, lr=lr, rank=rank, k_max=k_max,
                )
                if ref_run["status"] != "COMPLETE":
                    arm_results[arm] = {"status": "STOPPED", "reference_run": {k: v for k, v in ref_run.items() if k != "model"}}
                    break
                stage1_path = CKPT_DIR / f"{arm}_stage1_after_epoch1.pt"
                C.update_state(phase, "RUNNING_SCVRR_TRAINING", progress=f"arm={arm} resume_experiment_stage1")
                stage1 = _train_run(
                    arm=arm, data=data, pool_embeds=pool_embeds, hub_z=hb.hubness_z, teacher_records=teacher_records,
                    ledger=ledger, phase=phase, device=dev, epochs=epochs, seed=seed, lr=lr, rank=rank, k_max=k_max,
                    resume_after_epoch=1, save_stage1_path=stage1_path,
                )
                if stage1["status"] not in ("STAGE1_SAVED", "COMPLETE"):
                    arm_results[arm] = {"status": "STOPPED", "reference_run": {k: v for k, v in ref_run.items() if k != "model"}}
                    break
                C.update_state(phase, "RUNNING_SCVRR_TRAINING", progress=f"arm={arm} resume_experiment_resume_from_ckpt")
                resumed = _train_run(
                    arm=arm, data=data, pool_embeds=pool_embeds, hub_z=hb.hubness_z, teacher_records=teacher_records,
                    ledger=ledger, phase=phase, device=dev, epochs=epochs, seed=seed, lr=lr, rank=rank, k_max=k_max,
                    resume_ckpt_path=stage1_path,
                )
                if resumed["status"] != "COMPLETE":
                    arm_results[arm] = {"status": "STOPPED"}
                    break
                # compare final params & losses between uninterrupted vs stage1+resume
                max_diff = 0.0
                for k, v in ref_run["state_dict"].items():
                    d = float((v.float() - resumed["state_dict"][k].float()).abs().max().item())
                    max_diff = max(max_diff, d)
                # save final checkpoints (exploratory only; never used by formal experiments)
                torch.save(
                    {
                        "schema_version": "uarcap_gpu_idle_scvrr_final_ckpt_v1",
                        "exploratory_only_not_for_formal_gate_use": True,
                        "arm_name": arm,
                        "state_dict": ref_run["state_dict"],
                        "summary": ref_run["summary"],
                    },
                    CKPT_DIR / f"{arm}_exploratory_final.pt",
                )
                gs = ref_run["grad_stats"][0] if ref_run["grad_stats"] else {}
                arm_results[arm] = {
                    "status": "COMPLETE",
                    "arm_name": arm,
                    "spec": SC_VRR_ARM_SPECS[arm].__dict__,
                    "n_train_queries": len(teacher_records),
                    "n_pool_candidates": int(pool_embeds.shape[0]),
                    "epochs": epochs,
                    "lr": lr,
                    "rank": rank,
                    "k_max": k_max,
                    "seed": seed,
                    "n_trainable_params": int(ref_run["summary"].get("n_trainable_params", 0)),
                    "loss_history_uninterrupted": ref_run["loss_history"],
                    "loss_history_stage1_then_resumed": resumed["loss_history"],
                    "loss_decreased": bool(ref_run["loss_history"][0] > ref_run["loss_history"][-1]),
                    "loss_first": ref_run["loss_history"][0],
                    "loss_last": ref_run["loss_history"][-1],
                    "initial_gradient_check": gs,
                    "all_grads_finite_at_first_step": bool(gs and gs.get("n_finite_grad_tensors") == gs.get("n_trainable_tensors_with_grad")),
                    "nonzero_grad_tensors_at_first_step": int(gs.get("n_nonzero_grad_tensors", 0)),
                    "retriever_backward_steps_uninterrupted": ref_run["n_backward"],
                    "retriever_backward_steps_resume_experiment_total_cumulative": int(resumed["n_backward"]),
                    "llm_backward_steps": 0,
                    "checkpoint_stage1_path": str(stage1_path),
                    "checkpoint_stage1_sha256": C.sha256_file(stage1_path),
                    "resume_final_state_max_abs_param_diff_vs_uninterrupted": round(max_diff, 9),
                    "resume_loss_history_match": bool(ref_run["loss_history"] == resumed["loss_history"]),
                    "resume_exact_verified": bool(max_diff <= 1e-5 and ref_run["loss_history"] == resumed["loss_history"]),
                    "exploratory_weights_not_for_formal_use": True,
                }
                C.update_state(phase, "RUNNING_SCVRR_TRAINING", progress=f"arm={arm} done", items_done=len(arm_results), items_total=len(arms))
            out = {
                "schema_version": "uarcap_gpu_idle_priority3_scvrr_training_v1",
                "generated_utc": C.utc(),
                "formal_gate_status": "EXPLORATORY_IDLE_WINDOW_ONLY_NOT_FORMAL_PHASE1_PHASE2",
                "data_scope": {
                    "source": "train_512 canonical source-disjoint pool/query split (128 pool videos + 128 query videos) from split1683 real X-CLIP faithful_v2 q/I; real X-CLIP text embeddings of train_512 reference captions",
                    "teacher_signal": "IDF-weighted lexical bag-of-words cosine affinity over train_512 references (exploratory proxy; not U-VBF/U-SMI teacher and not formal shootout)",
                    "external_videoufo_pool_used": False,
                    "sealed_test_ids_used": False,
                },
                "gpu": {"device": dev, "llm_backward_steps": 0, "vram_limit_gib": 42.0, "threads": 2},
                "arms": arm_results,
                "ledger_snapshot": ledger.snapshot(output_dir_for_disk_audit=C.ROOT),
            }
            C.atomic_write_json(REPORT, out)
            final_status = "PREEMPTED" if C.stop_requested() and C.formal_preemption_check()[0] else ("STOPPED" if C.stop_requested() else "COMPLETE")
            C.update_state(phase, final_status, report_path=str(REPORT), last_ledger_snapshot=ledger.snapshot(output_dir_for_disk_audit=C.ROOT))
            return 0 if final_status == "COMPLETE" else 5
    except Exception as exc:
        C.update_state(phase, "ERROR", note=f"{type(exc).__name__}:{exc}", preempt_reason=C._STOP.get("reason"))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
