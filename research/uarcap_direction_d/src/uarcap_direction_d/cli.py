"""Unified CLI entrypoint for UARCap Direction D (local CPU build/test & BN server execution)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .block_exchange_builder import (
    build_track_a_direction_d_manifests,
    build_track_b_direction_d_manifest,
)
from .dependency_and_power_audit import (
    audit_track_a_dependency_and_power,
    audit_track_b_dependency_and_power,
)
from .historical_loader import (
    git_show_text,
    load_evcap_generated_captions,
    load_historical_ereal_predictions,
    load_msrvtt_youtube_cluster_map,
    verify_track_a_t1v1_t7v1_nesting,
)
from .io_utils import (
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    read_json,
    read_jsonl,
    resolve_git_sha,
    sha256_file,
    utcnow,
)
from .packager import generate_summary_markdown, package_delivery_directory
from .protocol import (
    EXCHANGE_SEED,
    PKG2_RESULTS_COMMIT,
    TRACK_B_MODELS,
    TRACK_B_NEW_CONDITIONS,
    build_frozen_protocol_dict,
)
from .queue_runner import run_full_queue_mock_e2e
from .replay_equivalence_gate import (
    evaluate_full_historical_reuse_gate,
    verify_track_a_replay_equivalence,
    verify_track_b_replay_equivalence,
)
from .server_pipeline import (
    run_server_analyze_and_package,
    run_server_formal_queue,
    run_server_replay_smoke_gate,
    run_server_swap_smoke_gate,
)
from .stats_track_a import analyze_track_a
from .stats_track_b import analyze_track_b
from .tokenizer_audit import (
    audit_track_a_tokenization,
    audit_track_b_tokenization,
    build_server_tokenizers_or_local_proxy,
)
from .track_a_adapter import launch_evcap_task
from .track_b_adapter import build_track_b_command
from .validator import validate_track_a_predictions, validate_track_b_predictions, write_validation_receipt
from .watchdog import patrol_once


def cmd_build_manifests(args: argparse.Namespace) -> None:
    pkg_root = Path(args.package_root).resolve()
    man_dir = pkg_root / "manifests"
    aud_dir = man_dir / "audits"
    man_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen inputs either from local files (BN server) or frozen Git commit (Windows dev)
    if args.ereal_manifest_path:
        ereal_items = read_jsonl(args.ereal_manifest_path)
    else:
        ereal_items = [
            json.loads(l)
            for l in git_show_text(
                args.git_repo,
                PKG2_RESULTS_COMMIT,
                "research/uarcap_pkg2_strengthening/manifests/EREAL_600_MANIFEST.jsonl",
            ).splitlines()
            if l.strip()
        ]

    if args.ext_test_cap_path:
        ext_test = read_json(args.ext_test_cap_path)
    else:
        ext_test = json.loads(
            git_show_text(args.git_repo, PKG2_RESULTS_COMMIT, "external/external_test_d7_cap.json")
        )

    if args.dev300_path:
        dev300 = {x.strip() for x in Path(args.dev300_path).read_text(encoding="utf-8").splitlines() if x.strip()}
    else:
        dev300 = {
            x.strip()
            for x in git_show_text(
                args.git_repo,
                PKG2_RESULTS_COMMIT,
                "research/uarcap_pkg2_strengthening/manifests/dev300_queries.txt",
            ).splitlines()
            if x.strip()
        }

    yt_map = load_msrvtt_youtube_cluster_map(args.msrvtt_videodatainfo) if args.msrvtt_videodatainfo and Path(args.msrvtt_videodatainfo).exists() else None

    # 1. Protocol freeze
    proto = build_frozen_protocol_dict()
    atomic_write_json(pkg_root / "DIRECTION_D_FROZEN_PROTOCOL.json", proto)

    # 2. Nesting check & Track A manifests
    nesting = verify_track_a_t1v1_t7v1_nesting(ext_test, None, dev300)
    assert nesting["strict_nesting_verified"], f"Track A nesting failed: {nesting}"
    cap_coh, sims_coh, cap_disp, sims_disp, ta_meta, ta_audit = build_track_a_direction_d_manifests(
        ext_test, dev300, youtube_source_map=yt_map, seed=EXCHANGE_SEED
    )

    atomic_write_json(man_dir / "TRACK_A_SWAP_COH_2990_CAP.json", cap_coh, indent=None)
    atomic_write_json(man_dir / "TRACK_A_SWAP_COH_2990_SIMS.json", sims_coh, indent=None)
    atomic_write_json(man_dir / "TRACK_A_SWAP_DISP_2990_CAP.json", cap_disp, indent=None)
    atomic_write_json(man_dir / "TRACK_A_SWAP_DISP_2990_SIMS.json", sims_disp, indent=None)
    atomic_write_json(man_dir / "TRACK_A_EXCHANGE_META_2990.json", ta_meta)
    atomic_write_text(man_dir / "dev300_queries.txt", "\n".join(sorted(dev300)) + "\n")

    # Replay16 deterministic held-out video list (first 16 held-out keys)
    heldout_keys = [k for k in sorted(ext_test.keys()) if Path(k).stem not in dev300]
    atomic_write_text(man_dir / "TRACK_A_REPLAY16_VIDEO_IDS.txt", "\n".join(heldout_keys[:16]) + "\n")

    # 3. Track B manifests (full 600, smoke 30, replay 20)
    tb_items, tb_audit = build_track_b_direction_d_manifest(ereal_items, seed=EXCHANGE_SEED)
    atomic_write_jsonl(man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl", tb_items)
    atomic_write_jsonl(man_dir / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl", tb_items[:30])
    atomic_write_jsonl(man_dir / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl", tb_items[:20])

    # 4. Tokenization audit (local proxy on Windows, real HF tokenizers on BN server)
    toks = build_server_tokenizers_or_local_proxy(None, require_real=False)
    tb_tok_audit = audit_track_b_tokenization(tb_items, toks)
    ta_tok_audit = audit_track_a_tokenization(
        ext_test, cap_coh, cap_disp, heldout_keys, toks["videollama"][0], toks["videollama"][1], toks["videollama"][2]
    )

    data_matching_audit = {
        "schema": "uarcap_direction_d.data_matching_audit.v1",
        "generated_utc": utcnow(),
        "track_a_nesting_audit": nesting,
        "track_a_exchange_audit": ta_audit,
        "track_a_tokenization_audit": ta_tok_audit,
        "track_b_exchange_audit": tb_audit,
        "track_b_tokenization_audit": tb_tok_audit,
    }
    atomic_write_json(aud_dir / "DATA_MATCHING_AUDIT.json", data_matching_audit)

    # 5. Dependency & Power Audit
    ereal_formal = read_json(args.ereal_formal_json) if args.ereal_formal_json and Path(args.ereal_formal_json).exists() else None
    g1_formal = read_json(args.g1_formal_json) if args.g1_formal_json and Path(args.g1_formal_json).exists() else None
    dep_audit = {
        "schema": "uarcap_direction_d.donor_dependency_and_power_audit.v1",
        "generated_utc": utcnow(),
        "track_a": audit_track_a_dependency_and_power(ta_meta, ext_test, yt_map, g1_formal),
        "track_b": audit_track_b_dependency_and_power(tb_items, ereal_formal),
    }
    atomic_write_json(aud_dir / "DONOR_DEPENDENCY_AND_POWER_AUDIT.json", dep_audit)

    # 6. Manifest SHA-256 ledger
    manifest_files = [
        pkg_root / "DIRECTION_D_FROZEN_PROTOCOL.json",
        man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl",
        man_dir / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl",
        man_dir / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl",
        man_dir / "TRACK_A_SWAP_COH_2990_CAP.json",
        man_dir / "TRACK_A_SWAP_COH_2990_SIMS.json",
        man_dir / "TRACK_A_SWAP_DISP_2990_CAP.json",
        man_dir / "TRACK_A_SWAP_DISP_2990_SIMS.json",
        man_dir / "TRACK_A_EXCHANGE_META_2990.json",
        man_dir / "TRACK_A_REPLAY16_VIDEO_IDS.txt",
        man_dir / "dev300_queries.txt",
        aud_dir / "DATA_MATCHING_AUDIT.json",
        aud_dir / "DONOR_DEPENDENCY_AND_POWER_AUDIT.json",
    ]
    sha_lines = [f"{sha256_file(p)}  {p.relative_to(pkg_root).as_posix()}" for p in manifest_files]
    atomic_write_text(man_dir / "DIRECTION_D_MANIFEST_SHA256SUMS.txt", "\n".join(sha_lines) + "\n")
    print(f"BUILT_FROZEN_MANIFESTS_OK ({len(sha_lines)} artifacts hashed)")


def cmd_preflight(args: argparse.Namespace) -> None:
    """BN Server preflight: verify paths, SHA-256, disk, real tokenizers, and Track A YouTube sources."""
    cfg = read_json(args.config)
    bn = cfg["bn_paths"]
    pkg_root = Path(args.package_root).resolve()
    out_dir = Path(args.runtime_root) / "gates"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Disk space check
    usage = shutil.disk_usage(str(Path(args.runtime_root) if Path(args.runtime_root).exists() else Path.cwd()))
    free_gb = round(usage.free / (1024 ** 3), 2)
    disk_ok = free_gb >= float(cfg["guards"]["min_free_disk_gb"])

    # 2. Asset SHA-256 verification
    exp_sha = cfg["expected_sha256"]
    asset_checks = {
        "evcap_eval_script": (bn["evcap_eval_script"], exp_sha["evcap_eval_script"]),
        "evcap_checkpoint": (bn["evcap_checkpoint"], exp_sha["evcap_checkpoint"]),
        "msrvtt_test_yaml": (bn["msrvtt_test_yaml"], exp_sha["msrvtt_test_yaml"]),
        "msrvtt_frame_tsv": (bn["msrvtt_frame_tsv"], exp_sha["msrvtt_frame_tsv"]),
        "frozen_A1_predictions": (bn["frozen_A1_pred"], exp_sha["frozen_A1_predictions"]),
        "frozen_T7V1_predictions": (bn["frozen_T7V1_pred"], exp_sha.get("frozen_T7V1_predictions")),
    }
    reuse_receipt = evaluate_full_historical_reuse_gate(asset_sha_checks=asset_checks)

    # 3. Real tokenizer verification (required on BN server unless --allow-proxy-tokenizer)
    model_dirs = {
        "videollama": bn["vicuna_dir"],
        "mistral": bn["model_paths"]["mistral"],
        "qwen35_9b": bn["model_paths"]["qwen35_9b"],
    }
    toks = build_server_tokenizers_or_local_proxy(model_dirs, require_real=not args.allow_proxy_tokenizer)
    tb_items = read_jsonl(pkg_root / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")
    tb_tok = audit_track_b_tokenization(tb_items, toks)

    ext_real = read_json(bn["external_test_d7_cap"])
    cap_coh = read_json(pkg_root / "manifests" / "TRACK_A_SWAP_COH_2990_CAP.json")
    cap_disp = read_json(pkg_root / "manifests" / "TRACK_A_SWAP_DISP_2990_CAP.json")
    dev300 = {x.strip() for x in (pkg_root / "manifests" / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    heldout_keys = [k for k in sorted(ext_real.keys()) if Path(k).stem not in dev300]
    ta_tok = audit_track_a_tokenization(
        ext_real, cap_coh, cap_disp, heldout_keys, toks["videollama"][0], toks["videollama"][1], toks["videollama"][2]
    )

    # 4. Track A YouTube source-collision check on test_videodatainfo.json
    yt_map = load_msrvtt_youtube_cluster_map(bn["msrvtt_videodatainfo"])
    ta_meta = read_json(pkg_root / "manifests" / "TRACK_A_EXCHANGE_META_2990.json")
    yt_collisions = 0
    for k in heldout_keys:
        vid = Path(k).stem
        q_yt = yt_map.get(vid, vid)
        m = ta_meta[k]
        if yt_map.get(m["swap_coh_donor_video_id"], m["swap_coh_donor_video_id"]) == q_yt:
            yt_collisions += 1
        for dvid in m["swap_disp_donor_video_ids"]:
            if yt_map.get(dvid, dvid) == q_yt:
                yt_collisions += 1

    passed = (
        disk_ok
        and reuse_receipt["overall_passed"]
        and tb_tok["preflight_token_gate_pass"]
        and ta_tok["preflight_token_gate_pass"]
        and yt_collisions == 0
    )
    receipt = {
        "schema": "uarcap_direction_d.server_preflight_receipt.v1",
        "generated_utc": utcnow(),
        "git_sha": resolve_git_sha(pkg_root),
        "overall_passed": passed,
        "disk_free_gb": free_gb,
        "disk_ok": disk_ok,
        "asset_sha_ok": reuse_receipt["overall_passed"],
        "asset_blockers": reuse_receipt["blockers"],
        "track_a_youtube_source_collisions": yt_collisions,
        "track_a_token_gate_pass": ta_tok["preflight_token_gate_pass"],
        "track_b_token_gate_pass": tb_tok["preflight_token_gate_pass"],
        "track_a_token_audit": ta_tok,
        "track_b_token_audit": tb_tok,
    }
    atomic_write_json(out_dir / "PREFLIGHT_RECEIPT.json", receipt)
    if not passed:
        print("PREFLIGHT_FAILED:", json.dumps({k: receipt[k] for k in ["disk_ok", "asset_blockers", "track_a_youtube_source_collisions", "track_a_token_gate_pass", "track_b_token_gate_pass"]}))
        sys.exit(2)
    print("PREFLIGHT_PASS")


def cmd_mock_e2e(args: argparse.Namespace) -> None:
    pkg_root = Path(args.package_root).resolve()
    man_dir = pkg_root / "manifests"
    dry_dir = pkg_root / "dry_run_artifacts"
    ext_test = json.loads(
        git_show_text(args.git_repo, PKG2_RESULTS_COMMIT, "external/external_test_d7_cap.json")
    )
    dev300 = {x.strip() for x in (man_dir / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    ta_meta = read_json(man_dir / "TRACK_A_EXCHANGE_META_2990.json")
    cap_coh = read_json(man_dir / "TRACK_A_SWAP_COH_2990_CAP.json")
    cap_disp = read_json(man_dir / "TRACK_A_SWAP_DISP_2990_CAP.json")
    tb_items = read_jsonl(man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")

    receipt = run_full_queue_mock_e2e(
        package_root=pkg_root,
        dry_run_root=dry_dir,
        ext_test_cap=ext_test,
        dev300_ids=dev300,
        track_a_meta=ta_meta,
        cap_coh=cap_coh,
        cap_disp=cap_disp,
        track_b_items=tb_items,
    )
    wd = patrol_once(
        runtime_root=dry_dir,
        state_path=dry_dir / "QUEUE_STATE_MOCK.json",
        dry_run=True,
    )
    atomic_write_json(dry_dir / "MOCK_WATCHDOG_PATROL.json", wd)
    print("MOCK_E2E_PASS:", json.dumps(receipt))


def cmd_watchdog(args: argparse.Namespace) -> None:
    rec = patrol_once(
        runtime_root=Path(args.runtime_root),
        state_path=Path(args.runtime_root) / "QUEUE_STATE_FORMAL.json",
        dry_run=args.dry_run,
    )
    print(json.dumps(rec))


def cmd_replay_smoke(args: argparse.Namespace) -> None:
    rec = run_server_replay_smoke_gate(Path(args.package_root), Path(args.config), Path(args.runtime_root))
    print("REPLAY_SMOKE_PASS:", json.dumps({"overall_passed": rec["overall_passed"]}))


def cmd_swap_smoke(args: argparse.Namespace) -> None:
    rec = run_server_swap_smoke_gate(Path(args.package_root), Path(args.config), Path(args.runtime_root))
    print("SWAP_SMOKE_PASS:", json.dumps({"overall_passed": rec["overall_passed"]}))


def cmd_formal_queue(args: argparse.Namespace) -> None:
    st = run_server_formal_queue(Path(args.package_root), Path(args.config), Path(args.runtime_root))
    print("FORMAL_QUEUE_COMPLETED:", json.dumps({"phase": st["phase"]}))


def cmd_analyze_package(args: argparse.Namespace) -> None:
    man = run_server_analyze_and_package(Path(args.package_root), Path(args.config), Path(args.runtime_root))
    print("ANALYZE_AND_PACKAGE_PASS:", json.dumps(man))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="uarcap-direction-d")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bm = sub.add_parser("build-manifests")
    p_bm.add_argument("--package-root", required=True)
    p_bm.add_argument("--git-repo", default=r"D:\Antigravity\UARCap_V3_0_GitStage")
    p_bm.add_argument("--ereal-manifest-path", default=None)
    p_bm.add_argument("--ext-test-cap-path", default=None)
    p_bm.add_argument("--dev300-path", default=None)
    p_bm.add_argument("--msrvtt-videodatainfo", default=None)
    p_bm.add_argument("--ereal-formal-json", default=None)
    p_bm.add_argument("--g1-formal-json", default=None)
    p_bm.set_defaults(func=cmd_build_manifests)

    p_pf = sub.add_parser("preflight")
    p_pf.add_argument("--package-root", required=True)
    p_pf.add_argument("--config", required=True)
    p_pf.add_argument("--runtime-root", required=True)
    p_pf.add_argument("--allow-proxy-tokenizer", action="store_true")
    p_pf.set_defaults(func=cmd_preflight)

    p_rs = sub.add_parser("run-replay-smoke")
    p_rs.add_argument("--package-root", required=True)
    p_rs.add_argument("--config", required=True)
    p_rs.add_argument("--runtime-root", required=True)
    p_rs.set_defaults(func=cmd_replay_smoke)

    p_ss = sub.add_parser("run-swap-smoke")
    p_ss.add_argument("--package-root", required=True)
    p_ss.add_argument("--config", required=True)
    p_ss.add_argument("--runtime-root", required=True)
    p_ss.set_defaults(func=cmd_swap_smoke)

    p_fq = sub.add_parser("run-formal-queue")
    p_fq.add_argument("--package-root", required=True)
    p_fq.add_argument("--config", required=True)
    p_fq.add_argument("--runtime-root", required=True)
    p_fq.set_defaults(func=cmd_formal_queue)

    p_ap = sub.add_parser("analyze-and-package")
    p_ap.add_argument("--package-root", required=True)
    p_ap.add_argument("--config", required=True)
    p_ap.add_argument("--runtime-root", required=True)
    p_ap.set_defaults(func=cmd_analyze_package)

    p_me = sub.add_parser("mock-e2e")
    p_me.add_argument("--package-root", required=True)
    p_me.add_argument("--git-repo", default=r"D:\Antigravity\UARCap_V3_0_GitStage")
    p_me.set_defaults(func=cmd_mock_e2e)

    p_wd = sub.add_parser("watchdog")
    p_wd.add_argument("--runtime-root", required=True)
    p_wd.add_argument("--dry-run", action="store_true")
    p_wd.set_defaults(func=cmd_watchdog)

    ns = parser.parse_args(argv)
    ns.func(ns)


if __name__ == "__main__":
    main()
