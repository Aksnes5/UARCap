"""Tests for Route F configuration loading, schema invariants, and platform path isolation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import pytest

from uarcap_route_f.config import (
    DEFAULT_CONFIG_PATH,
    MODULE_ROOT,
    ConfigValidationError,
    load_config,
    validate_config_dict,
)


def test_default_config_loads_and_matches_schema_basics() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    schema = json.loads((MODULE_ROOT / "configs" / "route_f_config.schema.json").read_text(encoding="utf-8"))
    for key in schema["required"]:
        assert key in cfg.raw
    assert cfg.model["visual_topn"] == 0
    assert cfg.model["num_frames"] == 16
    assert cfg.model["evidence_video_used"] is False
    assert cfg.experiment["new_human_annotation"] == 0
    assert cfg.experiment["new_human_adjudication"] == 0
    assert cfg.mcq_scoring["forbid_forced_single_letter"] is True
    assert cfg.runtime_limits["watchdog_interval_minutes"] == 30


def test_platform_path_isolation() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    srv = cfg.platform_paths("server")
    loc = cfg.platform_paths("local")
    assert srv["checkpoint_path"].startswith("/media/bn/")
    assert srv["gpu_lock_path"] == "/home/bn/videoufo_research/gpu.lock"
    assert "dry_run_root" in loc
    with pytest.raises(ConfigValidationError):
        cfg.platform_paths("invalid_os")


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["model"].__setitem__("visual_topn", 1),
        lambda d: d["model"].__setitem__("num_frames", 8),
        lambda d: d["experiment"].__setitem__("new_human_annotation", 1),
        lambda d: d["mcq_scoring"].__setitem__("forbid_forced_single_letter", False),
        lambda d: d["sample_plan"].__setitem__("require_source_disjoint_pilot_formal", False),
        lambda d: d["runtime_limits"].__setitem__("watchdog_interval_minutes", 15),
    ],
)
def test_config_rejects_scientific_invariant_violations(mutator) -> None:
    raw = copy.deepcopy(load_config(DEFAULT_CONFIG_PATH).raw)
    mutator(raw)
    with pytest.raises(ConfigValidationError):
        validate_config_dict(raw)
