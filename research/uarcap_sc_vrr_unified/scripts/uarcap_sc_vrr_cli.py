"""Production CLI for Unified 8-Arm Pure-Retriever `SC-VRR + EC-MULD` + Real `v5_sc_vrss_fixed` & Optional Extensions.

Subcommands:
  - `verify-protocol`: Zero-GPU verification of unified protocol lock, 8/8 arm support & cache salts.
  - `gate0r-proxy-discriminate`: Minimal ~0.35h A6000 Gate 0R (`U-NLL` vs `U-IDF` vs `U-SMI` vs `X-CLIP`) with persistent strict 5-beam cache.
  - `gate1b-patch-residual-probe`: Minimal ~0.10h CPU/GPU Gate 1b probing `I: [196, 512]` `UR-MaxSim` signal.
  - `train-and-eval-unified`: Full resumable 8-arm shootout (`SC-VRR`, real `v5_sc_vrss_fixed`, + 5 baselines) & nested DiD bootstrap.
  - `optional-ia-vbg-check`: Opt-in (`--enable-optional-extension`) `IA-VBG` (~162 params) vs `Uniform-Ret-Bias` (1 param).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_SRC = SCRIPT_DIR.parent / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from uarcap_sc_vrr.beam5_cache import (
    BEAM5_GEN_CACHE_SCHEMA,
    PersistentBeam5GenerationCache,
    build_server_beam5_cache_identity,
)
from uarcap_sc_vrr.expansion_pool import build_nested_compliant_scale_rows
from uarcap_sc_vrr.optional_extensions import IntrinsicAttentionVisualGateTorch, UniformRetBiasControlTorch
from uarcap_sc_vrr.protocol import (
    SC_VRR_PROTOCOL_REVISION,
    SC_VRR_U_SMI_CACHE_SALT,
    V5_CACHE_COMPAT_SALT,
    ensure_v5_validity_src_on_path,
    load_unified_protocol_lock,
    read_json,
)
from uarcap_sc_vrr.sc_vrr_model import (
    SC_VRR_ARM_SPECS,
    UNIFIED_ALL_ARMS,
    UNIFIED_ZERO_PARAM_ARMS,
)
from uarcap_sc_vrr.usmi_distill import (
    USMIGenerationUtilityScorer,
    run_gate0r_proxy_discrimination,
    run_gate1b_patch_residual_probe,
    run_unified_sc_vrr_train_and_eval,
)
from uarcap_sc_vrr.xclip_features import ChunkedHubnessCalibrator, XCLIPMultiAspectFeatureStore

ensure_v5_validity_src_on_path()
from uarcap_next_gen.cohort_builder import (  # noqa: E402
    extract_source_isolated_splits,
    select_canonical_one_video_per_source,
    verify_media_isolation_and_e_row_mapping,
)
from uarcap_next_gen.gpu_ledger import PersistentGPUBudgetLedger, load_and_verify_gpu_authorization  # noqa: E402
from uarcap_next_gen.sc_vrss_torch import XCLIPStage2Conditioner  # noqa: E402
from uarcap_next_gen.server_loaders import (  # noqa: E402
    DEFAULT_GPU_LOCK_PATH,
    NonBlockingGPULock,
    load_real_evcap_and_vicuna,
    load_real_xclip_model,
    load_videoufo_captions_and_sources_chunked,
    project_qformer_cache_to_llama_visual_embeds,
    resolve_qformer_cache_file,
    resolve_v42_ptb_scorer_class,
)
from uarcap_next_gen.u_idf_scorer import EVCapPromptBuilder, TrainingCorpusIDF  # noqa: E402


def _cuda_autocast(device_str: str):
    if str(device_str).startswith("cuda") and torch.cuda.is_available():
        return torch.amp.autocast("cuda", enabled=True)
    return contextlib.nullcontext()


def _resolve_brief_ids_path(spec: dict[str, Any]) -> str:
    """Resolve VideoUFO brief IDs path supporting BOTH server handoff (`E_videoufo_ids_path`) and legacy key."""
    feat = spec["features"]
    p = feat.get("E_videoufo_ids_path") or feat.get("videoufo_brief_ids_path")
    if not p:
        raise KeyError("server_config['features'] missing both 'E_videoufo_ids_path' and 'videoufo_brief_ids_path'")
    return str(p)


def _spot_check_csv_clip_ids(csv_clip_ids: list[str], n_e: int) -> dict[int, str]:
    if not csv_clip_ids:
        return {}
    indices = sorted({0, n_e // 4, n_e // 2, (3 * n_e) // 4, n_e - 1})
    return {i: str(csv_clip_ids[i]) for i in indices if 0 <= i < len(csv_clip_ids)}


def _load_server_bundle(server_config_path: str | Path) -> dict[str, Any]:
    spec = read_json(server_config_path)
    feat = spec["features"]
    ids_p = Path(feat["ids_train_split1683_path"])
    vid_ids = [ln.strip() for ln in ids_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    split_manifest = read_json(feat["source_split_manifest_path"])
    splits = extract_source_isolated_splits(split_manifest, vid_ids)
    refs_all = read_json(feat["references_json_path"])
    store = XCLIPMultiAspectFeatureStore(
        q_array=feat["q_train_split1683_path"],
        I_array=feat["I_train_split1683_path"],
        video_ids=vid_ids,
        video_to_source=splits["video_to_source"],
    )
    return {"spec": spec, "splits": splits, "refs_all": refs_all, "store": store}


def _score_ptb_fast_exact(ptb: Any, vid: str, pred: str, refs: list[str]) -> float:
    """Exact official PTB CIDEr using pre-tokenized references cached in `ptb._tok_refs_by_vid` when available."""
    tok_refs_map = getattr(ptb, "_tok_refs_by_vid", None)
    if isinstance(tok_refs_map, dict) and str(vid) in tok_refs_map:
        return float(ptb.score_single(vid, pred, refs=None))
    return float(ptb.score_single(vid, pred, refs=refs))


def _cmd_verify_protocol(_args: argparse.Namespace) -> int:
    lock = load_unified_protocol_lock()
    lock_arms = list(lock["same_pool_equal_compute_baselines"])
    code_arms = list(UNIFIED_ALL_ARMS)
    missing = [a for a in lock_arms if a not in code_arms]
    if missing:
        raise RuntimeError(f"PROTOCOL_ARM_GAP: locked arms missing in code: {missing}")
    print(
        json.dumps(
            {
                "status": "OK",
                "protocol_revision": SC_VRR_PROTOCOL_REVISION,
                "u_smi_cache_salt": SC_VRR_U_SMI_CACHE_SALT,
                "v5_cache_compat_salt": V5_CACHE_COMPAT_SALT,
                "beam5_gen_cache_schema": BEAM5_GEN_CACHE_SCHEMA,
                "primary_method": lock["primary_method"],
                "baselines": lock_arms,
                "zero_param_supported": list(UNIFIED_ZERO_PARAM_ARMS),
                "learned_supported_in_code": sorted(SC_VRR_ARM_SPECS.keys()),
                "cli_default_arms": code_arms,
                "all_required_arms_supported": True,
            },
            indent=2,
        )
    )
    return 0


def _cmd_gate1b_patch_residual_probe(args: argparse.Namespace) -> int:
    bundle = _load_server_bundle(args.server_config)
    spec, splits, refs_all, store = bundle["spec"], bundle["splits"], bundle["refs_all"], bundle["store"]
    E_mmap = np.load(spec["features"]["E_videoufo_path"], mmap_mode="r")
    csv_cids, _csv_srcs, all_caps = load_videoufo_captions_and_sources_chunked(spec["features"]["videoufo_csv_path"])
    iso_res = verify_media_isolation_and_e_row_mapping(
        isolation_receipt_path=args.isolation_receipt,
        E_shape=E_mmap.shape,
        videoufo_brief_ids_path=_resolve_brief_ids_path(spec),
        query_source_ids=sorted(splits["heldout_dev_sources"]),
        caption_csv_check_rows=_spot_check_csv_clip_ids(csv_cids, int(E_mmap.shape[0])),
    )
    dev_pairs = select_canonical_one_video_per_source(
        splits["heldout_dev_vids"], splits["video_to_source"], n_sources=int(args.n_dev_videos), salt="SCVRR_Gate1b_v1"
    )
    dev_qs = [store.get_query(v, device="cpu") for v, _ in dev_pairs]
    ref_bank = store.get_reference_query_bank(splits["train_512_vids"])

    lock_ctx = (
        NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu))
        if str(args.device).startswith("cuda")
        else contextlib.nullcontext()
    )
    with lock_ctx:
        hb = ChunkedHubnessCalibrator(k_hub=15, chunk_size=int(args.chunk_size), device=args.device).compute(
            E_mmap, ref_bank, active_row_indices=iso_res["compliant_active_rows"], scale_name="full_isolated"
        )
        rec = run_gate1b_patch_residual_probe(
            dev_queries=dev_qs,
            references_by_vid=refs_all,
            E_source=E_mmap,
            hubness_stats=hb,
            caption_lookup_fn=lambda gid: all_caps[int(gid)],
            output_dir=args.output_dir,
            pool_m=int(args.pool_size),
            chunk_size=int(args.chunk_size),
        )
    print(json.dumps(rec, indent=2))
    return 0


def _cmd_gate0r_proxy_discriminate(args: argparse.Namespace) -> int:
    auth = load_and_verify_gpu_authorization(args.auth_token_file, expected_gate="gate0r_proxy_discriminate")
    ledger = PersistentGPUBudgetLedger.from_authorization(args.budget_ledger, auth)
    bundle = _load_server_bundle(args.server_config)
    spec, splits, refs_all = bundle["spec"], bundle["splits"], bundle["refs_all"]
    cohort = read_json(args.cohort_json)
    items = list(cohort["items"] if isinstance(cohort, dict) else cohort)[: int(args.max_videos)]

    train512_vids = splits["train_512_vids"]
    corpus_idf = TrainingCorpusIDF.fit_from_training_references(refs_all, train512_vids)
    FrozenPTBCIDErScorer = resolve_v42_ptb_scorer_class()
    ptb = FrozenPTBCIDErScorer(
        training_refs_by_vid=refs_all,
        idf_corpus_video_ids=train512_vids,
        cocoeval_dir=spec["evcap"]["scorer_dir"],
        require_official_ptb=True,
    )

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        evcap, tok, beam_fn = load_real_evcap_and_vicuna(
            evcap_repo_root=spec["evcap"]["repo_root"],
            evcap_checkpoint_path=spec["evcap"]["checkpoint_path"],
            vicuna_dir=spec["evcap"]["vicuna_dir"],
            expected_ckpt_sha256=spec["evcap"]["checkpoint_sha256"],
            device=args.device,
        )
        prompt_text = Path(spec["evcap"]["production_prompt_file_path"]).read_text(encoding="utf-8")
        builder = EVCapPromptBuilder(tok, evcap.llama_model.model.embed_tokens, prompt_template=prompt_text)
        scorer = USMIGenerationUtilityScorer(
            evcap.llama_model,
            tok,
            corpus_idf,
            builder,
            lambda_intrusion=float(args.lambda_intrusion),
            cache_dir=Path(args.output_dir) / "usmi_cache",
        )

        autocast_on = bool(str(args.device).startswith("cuda") and torch.cuda.is_available())
        model_dtype = str(next(evcap.llama_model.parameters()).dtype)
        beam_ident = build_server_beam5_cache_identity(
            server_spec=spec,
            prompt_template_sha256=builder.template_sha256,
            ptb_scorer=ptb,
            model_dtype=model_dtype,
            autocast_enabled=autocast_on,
            beam_width=5,
            max_len=32,
            decode_seed=42,
        )
        b5_dir = Path(args.shared_beam5_cache_dir) if args.shared_beam5_cache_dir else (Path(args.output_dir) / "beam5_gen_cache")
        beam5_cache = PersistentBeam5GenerationCache(b5_dir, beam_ident)

        vis_cache: dict[str, torch.Tensor] = {}

        def _get_vis(vid: str) -> torch.Tensor:
            if vid not in vis_cache:
                p = resolve_qformer_cache_file(
                    vid,
                    checkpoint_sha256=spec["evcap"]["checkpoint_sha256"],
                    primary_ckpt_dir=spec["features"]["qformer_cache_ckpt_dir"],
                    fallback_dir=spec["features"]["qformer_cache_16x32x768_dir"],
                )
                vis_cache[vid] = project_qformer_cache_to_llama_visual_embeds(evcap, np.load(p), device=args.device)
            return vis_cache[vid]

        def _gen_cider(vid: str, caps: list[str], refs: list[str]) -> tuple[str, float]:
            built = builder.build(_get_vis(vid), caps)
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            with torch.no_grad(), _cuda_autocast(args.device):
                sent = beam_fn(
                    embeddings=built.prompt_embeds,
                    tokenizer=tok,
                    beam_width=5,
                    model=evcap.llama_model,
                )[0]
            pred = str(sent).strip().split("\n")[0].strip()
            return pred, _score_ptb_fast_exact(ptb, vid, pred, refs)

        rec = run_gate0r_proxy_discrimination(
            video_items=items,
            scorer=scorer,
            get_visual_embeds_fn=_get_vis,
            generate_and_cider_fn=_gen_cider,
            output_dir=args.output_dir,
            beam5_cache=beam5_cache,
            enforce_min_sources=1 if args.allow_small_gate0r_test else 64,
            ledger=ledger,
        )
        print(json.dumps(rec, indent=2))
    return 0


def _cmd_train_and_eval_unified(args: argparse.Namespace) -> int:
    auth = load_and_verify_gpu_authorization(args.auth_token_file, expected_gate="sc_vrr_unified_shootout")
    ledger = PersistentGPUBudgetLedger.from_authorization(args.budget_ledger, auth)
    bundle = _load_server_bundle(args.server_config)
    spec, splits, refs_all, store = bundle["spec"], bundle["splits"], bundle["refs_all"], bundle["store"]
    E_mmap = np.load(spec["features"]["E_videoufo_path"], mmap_mode="r")
    csv_cids, csv_srcs, all_caps = load_videoufo_captions_and_sources_chunked(spec["features"]["videoufo_csv_path"])

    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    unknown = [a for a in arms if a not in UNIFIED_ALL_ARMS]
    if unknown:
        raise ValueError(f"Unknown --arms entries: {unknown}; supported: {list(UNIFIED_ALL_ARMS)}")

    train_pairs = select_canonical_one_video_per_source(
        splits["train_512_vids"],
        splits["video_to_source"],
        n_sources=int(args.max_train_sources) if args.max_train_sources > 0 else None,
        salt="SCVRR_Unified_Train_v1",
    )
    dev_pairs = select_canonical_one_video_per_source(
        splits["heldout_dev_vids"],
        splits["video_to_source"],
        n_sources=int(args.n_dev_videos),
        salt="SCVRR_Unified_Dev_v1",
    )
    iso_res = verify_media_isolation_and_e_row_mapping(
        isolation_receipt_path=args.isolation_receipt,
        E_shape=E_mmap.shape,
        videoufo_brief_ids_path=_resolve_brief_ids_path(spec),
        query_source_ids=[s for _, s in train_pairs] + [s for _, s in dev_pairs],
        caption_csv_check_rows=_spot_check_csv_clip_ids(csv_cids, int(E_mmap.shape[0])),
    )
    nested_rows = build_nested_compliant_scale_rows(iso_res["compliant_active_rows"], chain_seed=int(args.chain_seed))

    train512_vids = splits["train_512_vids"]
    corpus_idf = TrainingCorpusIDF.fit_from_training_references(refs_all, train512_vids)
    FrozenPTBCIDErScorer = resolve_v42_ptb_scorer_class()
    ptb = FrozenPTBCIDErScorer(
        training_refs_by_vid=refs_all,
        idf_corpus_video_ids=train512_vids,
        cocoeval_dir=spec["evcap"]["scorer_dir"],
        require_official_ptb=True,
    )

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        xclip_cond: XCLIPStage2Conditioner | None = None
        if "v5_sc_vrss_fixed" in arms:
            xclip_model = load_real_xclip_model(
                xclip_repo_dir=spec["xclip"]["repo_dir"],
                checkpoint_path=spec["xclip"]["checkpoint_path"],
                expected_sha256=spec["xclip"]["checkpoint_sha256"],
                device=args.device,
            )
            xclip_cond = XCLIPStage2Conditioner(xclip_model, device=args.device)

        evcap, tok, beam_fn = load_real_evcap_and_vicuna(
            evcap_repo_root=spec["evcap"]["repo_root"],
            evcap_checkpoint_path=spec["evcap"]["checkpoint_path"],
            vicuna_dir=spec["evcap"]["vicuna_dir"],
            expected_ckpt_sha256=spec["evcap"]["checkpoint_sha256"],
            device=args.device,
        )
        prompt_text = Path(spec["evcap"]["production_prompt_file_path"]).read_text(encoding="utf-8")
        builder = EVCapPromptBuilder(tok, evcap.llama_model.model.embed_tokens, prompt_template=prompt_text)
        scorer = USMIGenerationUtilityScorer(
            evcap.llama_model,
            tok,
            corpus_idf,
            builder,
            lambda_intrusion=float(args.lambda_intrusion),
            cache_dir=Path(args.output_dir) / "usmi_cache",
        )

        autocast_on = bool(str(args.device).startswith("cuda") and torch.cuda.is_available())
        model_dtype = str(next(evcap.llama_model.parameters()).dtype)
        beam_ident = build_server_beam5_cache_identity(
            server_spec=spec,
            prompt_template_sha256=builder.template_sha256,
            ptb_scorer=ptb,
            model_dtype=model_dtype,
            autocast_enabled=autocast_on,
            beam_width=5,
            max_len=32,
            decode_seed=42,
        )
        b5_dir = Path(args.shared_beam5_cache_dir) if args.shared_beam5_cache_dir else (Path(args.output_dir) / "slate_gen_cache")
        beam5_cache = PersistentBeam5GenerationCache(b5_dir, beam_ident)

        vis_cache: dict[str, torch.Tensor] = {}

        def _get_vis(vid: str) -> torch.Tensor:
            if vid not in vis_cache:
                p = resolve_qformer_cache_file(
                    vid,
                    checkpoint_sha256=spec["evcap"]["checkpoint_sha256"],
                    primary_ckpt_dir=spec["features"]["qformer_cache_ckpt_dir"],
                    fallback_dir=spec["features"]["qformer_cache_16x32x768_dir"],
                )
                vis_cache[vid] = project_qformer_cache_to_llama_visual_embeds(evcap, np.load(p), device=args.device)
            return vis_cache[vid]

        def _gen_cider(vid: str, caps: list[str], refs: list[str]) -> tuple[str, float]:
            built = builder.build(_get_vis(vid), caps)
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            with torch.no_grad(), _cuda_autocast(args.device):
                sent = beam_fn(
                    embeddings=built.prompt_embeds,
                    tokenizer=tok,
                    beam_width=5,
                    model=evcap.llama_model,
                )[0]
            pred = str(sent).strip().split("\n")[0].strip()
            return pred, _score_ptb_fast_exact(ptb, vid, pred, refs)

        train_qs = [store.get_query(v, device="cpu") for v, _ in train_pairs]
        dev_qs = [store.get_query(v, device="cpu") for v, _ in dev_pairs]
        k_vals = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
        rec = run_unified_sc_vrr_train_and_eval(
            train_queries=train_qs,
            dev_queries=dev_qs,
            references_by_vid=refs_all,
            E_source=E_mmap,
            nested_scale_rows=nested_rows,
            caption_lookup_fn=lambda gid: all_caps[int(gid)],
            clip_source_lookup_fn=lambda gid: csv_srcs[int(gid)],
            utility_scorer=scorer,
            get_visual_embeds_fn=_get_vis,
            generate_and_cider_fn=_gen_cider,
            output_dir=args.output_dir,
            xclip_cond=xclip_cond,
            beam5_cache=beam5_cache,
            k_values=k_vals,
            arms=arms,
            rank=int(args.rank),
            epochs=int(args.epochs),
            eval_pool_size=int(args.eval_pool_size),
            seed=int(args.seed),
            chunk_size=int(args.chunk_size),
            device=args.device,
            ledger=ledger,
        )
        print(json.dumps(rec, indent=2))
    return 0


def _cmd_optional_ia_vbg_check(args: argparse.Namespace) -> int:
    if not args.enable_optional_extension:
        raise RuntimeError(
            "OPTIONAL_EXTENSION_DISABLED: IA-VBG is strictly optional (pure-retriever SC-VRR is default). "
            "Pass --enable-optional-extension explicitly to run this check."
        )
    ia = IntrinsicAttentionVisualGateTorch(num_llama_layers=int(args.num_layers))
    unif = UniformRetBiasControlTorch(num_llama_layers=int(args.num_layers))
    print(
        json.dumps(
            {
                "status": "OPTIONAL_IA_VBG_READY",
                "ia_vbg_trainable_params": ia.count_parameters(),
                "uniform_ret_bias_control_params": unif.count_parameters(),
                "gate_boundary": "ret_end",
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UARCap Unified 8-Arm Pure-Retriever SC-VRR + Real V5 SC-VRSS CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("verify-protocol", help="Zero-GPU verify unified protocol lock, 8/8 arms & cache salts")
    p0.set_defaults(func=_cmd_verify_protocol)

    p1b = sub.add_parser("gate1b-patch-residual-probe", help="Minimal Gate 1b frozen patch recall probe")
    p1b.add_argument("--server-config", required=True)
    p1b.add_argument("--isolation-receipt", required=True)
    p1b.add_argument("--output-dir", required=True)
    p1b.add_argument("--n-dev-videos", type=int, default=128)
    p1b.add_argument("--pool-size", type=int, default=128)
    p1b.add_argument("--chunk-size", type=int, default=65536)
    p1b.add_argument("--device", default="cpu")
    p1b.add_argument("--gpu-lock-path", default=DEFAULT_GPU_LOCK_PATH)
    p1b.add_argument("--authorize-gpu", action="store_true")
    p1b.set_defaults(func=_cmd_gate1b_patch_residual_probe)

    p0r = sub.add_parser("gate0r-proxy-discriminate", help="Minimal Gate 0R U-NLL vs Fixed U-IDF vs U-SMI test")
    p0r.add_argument("--server-config", required=True)
    p0r.add_argument("--cohort-json", required=True)
    p0r.add_argument("--output-dir", required=True)
    p0r.add_argument("--shared-beam5-cache-dir", default=None, help="Optional shared strict 5-beam generation cache dir")
    p0r.add_argument("--max-videos", type=int, default=64)
    p0r.add_argument("--lambda-intrusion", type=float, default=1.5)
    p0r.add_argument("--allow-small-gate0r-test", action="store_true", help="Test-only flag; formal Gate 0R enforces 64 sources")
    p0r.add_argument("--auth-token-file", required=True)
    p0r.add_argument("--budget-ledger", required=True)
    p0r.add_argument("--gpu-lock-path", default=DEFAULT_GPU_LOCK_PATH)
    p0r.add_argument("--device", default="cuda:0")
    p0r.add_argument("--authorize-gpu", action="store_true")
    p0r.set_defaults(func=_cmd_gate0r_proxy_discriminate)

    pt = sub.add_parser("train-and-eval-unified", help="Full 8-arm shootout (`SC-VRR`, real `v5_sc_vrss_fixed` & baselines)")
    pt.add_argument("--server-config", required=True)
    pt.add_argument("--isolation-receipt", required=True)
    pt.add_argument("--output-dir", required=True)
    pt.add_argument("--shared-beam5-cache-dir", default=None, help="Optional shared strict 5-beam generation cache dir")
    pt.add_argument("--max-train-sources", type=int, default=512)
    pt.add_argument("--n-dev-videos", type=int, default=256)
    pt.add_argument("--k-values", default="5,7")
    pt.add_argument("--arms", default=",".join(UNIFIED_ALL_ARMS))
    pt.add_argument("--rank", type=int, default=64)
    pt.add_argument("--epochs", type=int, default=8)
    pt.add_argument("--eval-pool-size", type=int, default=128)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--chain-seed", type=int, default=42)
    pt.add_argument("--lambda-intrusion", type=float, default=1.5)
    pt.add_argument("--chunk-size", type=int, default=65536)
    pt.add_argument("--auth-token-file", required=True)
    pt.add_argument("--budget-ledger", required=True)
    pt.add_argument("--gpu-lock-path", default=DEFAULT_GPU_LOCK_PATH)
    pt.add_argument("--device", default="cuda:0")
    pt.add_argument("--authorize-gpu", action="store_true")
    pt.set_defaults(func=_cmd_train_and_eval_unified)

    po = sub.add_parser("optional-ia-vbg-check", help="Opt-in check for optional ~162-param IA-VBG vs 1-param control")
    po.add_argument("--enable-optional-extension", action="store_true")
    po.add_argument("--num-layers", type=int, default=32)
    po.set_defaults(func=_cmd_optional_ia_vbg_check)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
