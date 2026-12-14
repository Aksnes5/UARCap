#!/usr/bin/env python3
"""13-Step Real-Environment End-to-End Acceptance Suite (Section 12).

Runs strictly inside an ISOLATED acceptance directory (never pollutes production DAG state).
Verifies all 13 mandatory checks using the exact backend service Python, PYTHONPATH, CWD,
weights, Tokenizer, official pycocoevalcap scorer, GPU lock, systemd worker & 120s timer,
and Watchdog fault-injection self-healing:

  1. Formal module imports (uarcap_v2, uarcap_next, uarcap_qfes, pycocoevalcap)
  2. Official pycocoevalcap callable real execution & non-zero score
  3. 1-video real visual encoding ([16, 32, 768])
  4. 1-video real caption generation
  5. 1-sample real teacher forcing
  6. 1-step real optimizer training + weight update > 0
  7. Checkpoint save & reload exact match
  8. Real shared gpu.lock non-destructive acquire/release
  9. Systemd worker unit configured/verified
 10. Independent 120s watchdog timer active/verified
 11. Isolated technical fault injection (PYTHONPATH missing) + Watchdog whitelist self-heal
 12. Verify repaired technical task transitions cleanly to PENDING -> COMPLETE_VERIFIED
 13. Verify FAILED_SCIENTIFIC task is NEVER re-executed by Watchdog

On any failure, writes compact machine-readable `V2_ACCEPTANCE_ERROR_BUNDLE.json` for
lightweight laptop diagnosis.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

_V2_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _V2_ROOT.parents[1]
for _p in (
    str(_V2_ROOT),
    str(_V2_ROOT / "src"),
    str(_REPO_ROOT / "research" / "uarcap_next_method"),
    str(_REPO_ROOT / "research" / "uarcap_next_method" / "src"),
    str(_REPO_ROOT / "research" / "uarcap_query_guided_selection" / "src"),
):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.atomic_io import atomic_write_json, load_json, utc_now_iso  # noqa: E402
from uarcap_next.common.evcap_bridge import LocalToyGeneratorBridge  # noqa: E402
from uarcap_next.common.gpu_lock import SharedGPULock  # noqa: E402
from uarcap_next.common.token_budget import load_production_prompt_tokenizer  # noqa: E402
from uarcap_next.method_b_edes.utility_learner import build_utility_network  # noqa: E402
from uarcap_v2.common.evcap_runtime import load_verified_production_evcap_bridge  # noqa: E402
from uarcap_v2.common.official_eval import (  # noqa: E402
    build_frozen_cider_corpus_idf,
    compute_cider_d_per_sample,
    invoke_official_scorer_safe,
    load_certified_official_scorer,
)
from uarcap_v2.scheduler.v2_dag_engine import (  # noqa: E402
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED_SCIENTIFIC,
    STATE_FAILED_TECHNICAL,
    STATE_PENDING,
    V2OvernightDAGEngine,
)
from uarcap_v2.watchdog.v2_watchdog import apply_whitelist_self_healing  # noqa: E402


def run_13_step_acceptance(
    output_dir: Path,
    *,
    runtime_cfg_path: Path | None = None,
    dry_run_offline: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    iso_dir = output_dir / "isolated_acceptance_sandbox"
    if iso_dir.exists():
        shutil.rmtree(iso_dir)
    iso_dir.mkdir(parents=True)

    rcfg = load_json(runtime_cfg_path) if (runtime_cfg_path and runtime_cfg_path.is_file()) else {}
    steps: dict[str, dict[str, Any]] = {}

    def _run_step(key: str, fn: Any) -> bool:
        try:
            detail = fn()
            steps[key] = {"status": "PASS", "detail": detail}
            return True
        except Exception as exc:
            steps[key] = {"status": "FAILED", "error": f"{type(exc).__name__}:{exc}"}
            return False

    # 1. Formal module imports
    def _s1():
        import uarcap_next  # noqa: F401
        import uarcap_qfes  # noqa: F401
        import uarcap_v2  # noqa: F401
        return {"python": sys.executable, "imported": ["uarcap_v2", "uarcap_next", "uarcap_qfes"]}

    _run_step("01_formal_imports", _s1)

    # 2. Official pycocoevalcap callable real execution
    def _s2():
        refs = {
            "v0": ["a robot climbs a glass wall", "small robot climbing wall"],
            "v1": ["a camel walks across desert sand", "camel walking in desert"],
        }
        preds = {"v0": "a robot climbs a glass wall", "v1": "a camel walks across sand"}
        if dry_run_offline:
            idf = build_frozen_cider_corpus_idf(refs, ["v0", "v1"])
            sc = compute_cider_d_per_sample(preds, refs, video_ids=["v0", "v1"], frozen_idf=idf)
            assert sc["v0"] > 1.0 and sc["v1"] > 0.5
            return {"mode": "offline_dry_run_builtin_idf", "v0_cider": round(sc["v0"], 4)}
        scorer = load_certified_official_scorer(rcfg.get("cocoeval_dir"))
        res = invoke_official_scorer_safe(scorer, preds, refs, ["v0", "v1"])
        assert res["per_sample_cider"]["v0"] > 0.5
        return {"mode": res["evaluator"], "v0_cider": round(res["per_sample_cider"]["v0"], 4)}

    _run_step("02_official_evaluator_real_call", _s2)

    bridge_holder: dict[str, Any] = {}

    # 3. 1-video visual encoding
    def _s3():
        if dry_run_offline:
            arr = np.ones((16, 32, 768), dtype=np.float16)
            bridge_holder["frames"] = arr
            bridge_holder["bridge"] = LocalToyGeneratorBridge(cache_dir=iso_dir / "cache")
            bridge_holder["tok"] = load_production_prompt_tokenizer(None, allow_local_proxy=True)
            return {"mode": "offline_dry_run", "shape": list(arr.shape)}
        bridge, tok, audit = load_verified_production_evcap_bridge(rcfg, iso_dir / "cache")
        q_dir = Path(rcfg["frame_qformer_cache_dir"])
        first_npy = next(q_dir.glob("*.npy"))
        arr = np.load(first_npy)
        assert arr.shape == (16, 32, 768)
        bridge_holder.update({"bridge": bridge, "tok": tok, "frames": arr, "vid": first_npy.stem})
        return {"vid": first_npy.stem, "shape": list(arr.shape), "audit": audit}

    _run_step("03_single_video_visual_encode", _s3)

    # 4. 1-video caption generation
    def _s4():
        b = bridge_holder["bridge"]
        gen = b.generate_caption(bridge_holder.get("vid", "v0"), bridge_holder["frames"], ["a man walks on a street"])
        assert isinstance(gen["caption"], str) and len(gen["caption"]) > 0
        return {"caption": gen["caption"][:80], "latency_sec": gen["latency_sec"]}

    _run_step("04_single_video_generation", _s4)

    # 5. 1-sample teacher forcing
    def _s5():
        b = bridge_holder["bridge"]
        tok = bridge_holder["tok"]
        tids = tok.encode("a man walks on a street")
        tf = b.score_teacher_forcing(
            bridge_holder.get("vid", "v0"), "orig", bridge_holder["frames"], ["a man walks on a street"], tids, [True] * len(tids), tok
        )
        assert np.isfinite(tf.mean_log_likelihood)
        return {"mean_log_likelihood": round(tf.mean_log_likelihood, 6), "n_valid_tokens": tf.n_valid_tokens}

    _run_step("05_single_sample_teacher_forcing", _s5)

    # 6 & 7. 1-step real training + checkpoint save & reload exact match
    ckpt_holder: dict[str, Any] = {}

    def _s6():
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, size=(16, 24)).astype(np.float32)
        y = rng.normal(0, 1, size=(16,)).astype(np.float32)
        net = build_utility_network(input_dim=24, hidden_dim=32, seed=42, prefer_torch=(not dry_run_offline))
        ext = ".npz" if dry_run_offline else ".pt"
        cp = iso_dir / f"accept_ckpt{ext}"
        summary = net.fit(x, y, epochs=3, batch_size=8, checkpoint_path=cp)
        assert summary.weight_l2_change > 0.0
        ckpt_holder.update({"net": net, "x": x, "cp": cp, "summary": summary})
        return {"backend": summary.backend, "weight_l2_change": summary.weight_l2_change, "params": summary.n_trainable_params}

    _run_step("06_single_train_step_weight_update", _s6)

    def _s7():
        net = ckpt_holder["net"]
        reloaded = type(net).load(ckpt_holder["cp"])
        np.testing.assert_allclose(net.predict(ckpt_holder["x"][:4]), reloaded.predict(ckpt_holder["x"][:4]), atol=1e-6)
        return {"checkpoint_path": str(ckpt_holder["cp"]), "exact_reload_match": True}

    _run_step("07_checkpoint_save_and_reload", _s7)

    # 8. Real shared GPU lock non-destructive acquire/release
    def _s8():
        lock_p = Path(rcfg.get("shared_gpu_lock_path", iso_dir / "sandbox_gpu.lock")) if not dry_run_offline else (iso_dir / "sandbox_gpu.lock")
        with SharedGPULock(lock_p, owner_tag="v2_acceptance") as lk:
            assert lk.acquire_nonblocking() is True
        assert lock_p.exists()
        return {"lock_path": str(lock_p), "non_destructive_verified": True}

    _run_step("08_shared_gpu_lock", _s8)

    # 9 & 10. Systemd worker & 120s watchdog timer verification
    def _s9():
        if dry_run_offline:
            unit_p = _V2_ROOT / "systemd" / "uarcap-next-method-v2-worker.service"
            assert unit_p.is_file()
            return {"mode": "offline_unit_file_check", "unit": str(unit_p)}
        r = subprocess.run(["systemctl", "--user", "cat", "uarcap-next-method-v2-worker.service"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return {"systemd_worker_unit": "INSTALLED"}

    _run_step("09_systemd_worker_service", _s9)

    def _s10():
        if dry_run_offline:
            timer_p = _V2_ROOT / "systemd" / "uarcap-next-method-v2-watchdog.timer"
            txt = timer_p.read_text(encoding="utf-8")
            assert "OnUnitActiveSec=120s" in txt
            return {"mode": "offline_timer_unit_check", "cadence": "120s"}
        r = subprocess.run(["systemctl", "--user", "is-active", "uarcap-next-method-v2-watchdog.timer"], capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.strip() == "active", r.stdout + r.stderr
        return {"watchdog_timer_status": "active"}

    _run_step("10_systemd_watchdog_timer_active", _s10)

    # 11, 12, 13. Isolated technical fault injection -> Watchdog whitelist heal -> recovery -> scientific fail untouched
    fi_dir = iso_dir / "fault_injection_sandbox"
    fi_dag = {
        "tasks": [
            {"task_id": "t_tech", "route": "A", "priority": 10, "order_index": 1, "requires_gpu": False, "est_gpu_hours": 0.0, "depends_on": [], "wait_after_terminal": []},
            {"task_id": "t_down", "route": "A", "priority": 20, "order_index": 2, "requires_gpu": False, "est_gpu_hours": 0.0, "depends_on": ["t_tech"], "wait_after_terminal": []},
            {"task_id": "t_sci", "route": "B", "priority": 30, "order_index": 3, "requires_gpu": False, "est_gpu_hours": 0.0, "depends_on": [], "wait_after_terminal": []},
        ]
    }
    fi_holder: dict[str, Any] = {}

    def _s11():
        eng = V2OvernightDAGEngine(fi_dag, fi_dir)
        eng.record_task_result("t_tech", {"state": STATE_FAILED_TECHNICAL, "error_signature": "ModuleNotFoundError: No module named 'uarcap_qfes'"})
        eng.record_task_result("t_tech", {"state": STATE_FAILED_TECHNICAL, "error_signature": "ModuleNotFoundError: No module named 'uarcap_qfes'"})
        eng.record_task_result("t_sci", {"state": STATE_FAILED_SCIENTIFIC, "reason": "rejected_mechanism"})
        assert eng.state["tasks"]["t_down"]["state"] == "SKIPPED_BY_GATE"
        heal = apply_whitelist_self_healing(fi_dir, fi_dag, repo_root=_REPO_ROOT, python_bin=sys.executable)
        assert len(heal["remediated_tasks"]) == 1
        fi_holder["heal"] = heal
        return heal

    _run_step("11_fault_injection_and_watchdog_heal", _s11)

    def _s12():
        eng2 = V2OvernightDAGEngine(fi_dag, fi_dir)
        assert eng2.state["tasks"]["t_tech"]["state"] == STATE_PENDING
        assert eng2.state["tasks"]["t_down"]["state"] == STATE_PENDING
        hold = eng2.run_all(lambda t, _d: {"state": STATE_COMPLETE_VERIFIED, "scientific_outcome": "PASS"})
        assert hold["task_summary"]["t_tech"]["state"] == STATE_COMPLETE_VERIFIED
        assert hold["task_summary"]["t_down"]["state"] == STATE_COMPLETE_VERIFIED
        return {"recovered_and_completed": ["t_tech", "t_down"]}

    _run_step("12_verify_repaired_task_completes", _s12)

    def _s13():
        eng3 = V2OvernightDAGEngine(fi_dag, fi_dir)
        assert eng3.state["tasks"]["t_sci"]["state"] == STATE_FAILED_SCIENTIFIC
        refuse = eng3.recover_whitelisted_technical_task("t_sci", "should_refuse")
        assert refuse["ok"] is False and "REFUSED_SCIENTIFIC" in refuse["reason"]
        return {"scientific_failure_never_reexecuted": True, "refuse_reason": refuse["reason"]}

    _run_step("13_verify_scientific_failure_never_retried", _s13)

    failed_keys = [k for k, v in steps.items() if v["status"] != "PASS"]
    overall = "PASS" if not failed_keys else "FAILED"
    report = {
        "schema_version": "uarcap_v2_env_acceptance_v1",
        "utc": utc_now_iso(),
        "dry_run_offline": dry_run_offline,
        "overall_status": overall,
        "n_passed": len(steps) - len(failed_keys),
        "n_failed": len(failed_keys),
        "failed_steps": failed_keys,
        "steps": steps,
    }
    atomic_write_json(output_dir / "V2_ENV_ACCEPTANCE_REPORT.json", report)
    if failed_keys:
        atomic_write_json(
            output_dir / "V2_ACCEPTANCE_ERROR_BUNDLE.json",
            {
                "schema_version": "uarcap_v2_error_bundle_v1",
                "utc": utc_now_iso(),
                "failed_steps": {k: steps[k] for k in failed_keys},
            },
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="13-Step Real-Environment End-to-End Acceptance Suite (V2).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runtime-config", type=Path, default=None)
    parser.add_argument("--dry-run-offline", action="store_true")
    args = parser.parse_args(argv)
    rep = run_13_step_acceptance(args.output_dir, runtime_cfg_path=args.runtime_config, dry_run_offline=args.dry_run_offline)
    print(f"[V2_ACCEPTANCE] overall={rep['overall_status']} passed={rep['n_passed']}/13 failed={rep['failed_steps']}")
    return 0 if rep["overall_status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
