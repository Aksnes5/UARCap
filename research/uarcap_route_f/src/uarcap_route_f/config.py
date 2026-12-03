"""Configuration loading, schema validation, and Windows/Linux path isolation for Route F."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .io_utils import read_json

MODULE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG_PATH = MODULE_ROOT / "configs" / "route_f_config.json"

REQUIRED_TOP_KEYS = {
    "schema",
    "protocol_id",
    "model",
    "experiment",
    "caption_generation",
    "mcq_scoring",
    "parser_gates",
    "sample_plan",
    "runtime_limits",
    "server_paths",
    "local_paths",
}


class ConfigValidationError(ValueError):
    """Raised when Route F configuration fails strict schema or scientific invariant checks."""


@dataclass(frozen=True)
class RouteFConfig:
    raw: dict[str, Any]
    source_path: Path

    @property
    def protocol_id(self) -> str:
        return str(self.raw["protocol_id"])

    @property
    def model(self) -> dict[str, Any]:
        return self.raw["model"]

    @property
    def experiment(self) -> dict[str, Any]:
        return self.raw["experiment"]

    @property
    def caption_generation(self) -> dict[str, Any]:
        return self.raw["caption_generation"]

    @property
    def mcq_scoring(self) -> dict[str, Any]:
        return self.raw["mcq_scoring"]

    @property
    def parser_gates(self) -> dict[str, Any]:
        return self.raw["parser_gates"]

    @property
    def sample_plan(self) -> dict[str, Any]:
        return self.raw["sample_plan"]

    @property
    def runtime_limits(self) -> dict[str, Any]:
        return self.raw["runtime_limits"]

    def platform_paths(self, profile: str | None = None) -> dict[str, str]:
        if profile is None:
            import os

            profile = "local" if os.name == "nt" else "server"
        if profile == "server":
            return dict(self.raw["server_paths"])
        if profile == "local":
            return dict(self.raw["local_paths"])
        raise ConfigValidationError(f"Unknown path profile: {profile!r} (expected 'server' or 'local')")


def validate_config_dict(cfg: dict[str, Any]) -> None:
    if not isinstance(cfg, dict):
        raise ConfigValidationError("Config root must be a JSON object.")

    missing = REQUIRED_TOP_KEYS - set(cfg.keys())
    if missing:
        raise ConfigValidationError(f"Missing required config keys: {sorted(missing)}")

    if cfg["schema"] != "uarcap_route_f.config.v1":
        raise ConfigValidationError(f"Unexpected config schema: {cfg['schema']!r}")

    model = cfg["model"]
    if int(model.get("visual_topn", -1)) != 0:
        raise ConfigValidationError("Route F invariant violated: model.visual_topn MUST be 0.")
    if int(model.get("num_frames", 0)) != 16:
        raise ConfigValidationError("Route F invariant violated: model.num_frames MUST be 16.")
    if len(str(model.get("checkpoint_sha256", ""))) != 64:
        raise ConfigValidationError("model.checkpoint_sha256 must be a 64-char SHA-256 hex digest.")

    exp = cfg["experiment"]
    budgets = exp.get("budgets", {})
    if sorted(budgets.keys()) != ["B_LARGE", "B_SMALL"]:
        raise ConfigValidationError(f"Expected budgets ['B_LARGE', 'B_SMALL']; got {sorted(budgets.keys())}")
    if int(budgets["B_SMALL"]["n_background"]) != 0 or int(budgets["B_SMALL"]["total_entries"]) != 1:
        raise ConfigValidationError("B_SMALL must have 0 background entries and 1 total entry (core cue only).")
    if int(budgets["B_LARGE"]["n_background"]) < 1:
        raise ConfigValidationError("B_LARGE must have >= 1 controlled background entries.")
    if int(budgets["B_LARGE"]["total_entries"]) != int(budgets["B_LARGE"]["n_background"]) + 1:
        raise ConfigValidationError("B_LARGE.total_entries must equal n_background + 1.")

    if exp.get("cue_conditions") != ["NEU", "NEG", "POS"]:
        raise ConfigValidationError("experiment.cue_conditions must be ['NEU', 'NEG', 'POS'].")
    if exp.get("core_cue_conditions") != ["NEU", "NEG"]:
        raise ConfigValidationError("experiment.core_cue_conditions must be ['NEU', 'NEG'].")
    if exp.get("protocols") != ["CAPTION", "MCQ"]:
        raise ConfigValidationError("experiment.protocols must be ['CAPTION', 'MCQ'].")
    if exp.get("primary_estimand") != "D = I_caption - I_QA":
        raise ConfigValidationError("experiment.primary_estimand must be 'D = I_caption - I_QA'.")
    if int(exp.get("new_human_annotation", -1)) != 0 or int(exp.get("new_human_adjudication", -1)) != 0:
        raise ConfigValidationError("Zero new human annotation and zero new adjudication are hard constraints.")

    mcq = cfg["mcq_scoring"]
    if mcq.get("primary_scoring_rule") != "OPTION_TEXT_CLEAN_MEAN_LOGPROB":
        raise ConfigValidationError("mcq_scoring.primary_scoring_rule must be OPTION_TEXT_CLEAN_MEAN_LOGPROB.")
    if mcq.get("forbid_forced_single_letter") is not True:
        raise ConfigValidationError("mcq_scoring.forbid_forced_single_letter must be true.")

    cap = cfg["caption_generation"]
    if int(cap.get("beam_width", 0)) < 1 or int(cap.get("max_new_tokens", 0)) < 8:
        raise ConfigValidationError("caption_generation requires beam_width >= 1 and max_new_tokens >= 8.")

    sp = cfg["sample_plan"]
    if int(sp.get("pilot_n", 0)) < 10:
        raise ConfigValidationError("sample_plan.pilot_n must be >= 10.")
    if int(sp.get("formal_primary_n", 0)) < 100:
        raise ConfigValidationError("sample_plan.formal_primary_n must be >= 100.")
    if sp.get("require_source_disjoint_pilot_formal") is not True:
        raise ConfigValidationError("Pilot and formal splits MUST be strictly source-disjoint.")

    gates = cfg["parser_gates"]
    for key in (
        "pilot_min_valid_caption_rate",
        "pilot_min_action_detection_rate",
        "pilot_max_ambiguity_rate",
        "pilot_max_vram_mib",
    ):
        if key not in gates:
            raise ConfigValidationError(f"Missing parser_gates key: {key}")

    rt = cfg["runtime_limits"]
    if int(rt.get("watchdog_interval_minutes", 0)) != 30:
        raise ConfigValidationError("runtime_limits.watchdog_interval_minutes must be 30.")
    if int(rt.get("max_recoverable_retries", 0)) < 1:
        raise ConfigValidationError("runtime_limits.max_recoverable_retries must be >= 1.")


def load_config(path: Path | None = None) -> RouteFConfig:
    target = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = read_json(target)
    validate_config_dict(raw)
    return RouteFConfig(raw=raw, source_path=target.resolve())
