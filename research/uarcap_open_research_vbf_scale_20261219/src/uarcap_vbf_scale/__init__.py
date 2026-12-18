"""UARCap VBF-Scale: Visual-Bayes-Factor Corpus-Scaling Retrieval & Calibrated Generation."""

from .sr_net import (
    SRNetConfig,
    ScaleRobustSubmodularRetriever,
    compute_submodular_set_value,
    gram_schmidt_logdet_gains,
    temporal_facility_location_gains,
)
from .u_vbf_scorer import UVBF_CACHE_SALT, UVBF_CACHE_SCHEMA_VERSION, UVBFUtilityScorer
from .vbf_decoder import (
    VBFDecodeConfig,
    compute_vbf_token_discrimination_auroc,
    naive_blind_cad_logprobs,
    vbf_beam_search_decode,
    vbf_calibrate_next_token_logprobs,
)
from .runner import (
    compute_corpus_geometry_stats,
    run_gate_vbf0_probe,
    run_vbf_scale_factorial_shootout,
    select_qb_norm_mmr,
    select_topk_raw,
)

__all__ = [
    "SRNetConfig",
    "ScaleRobustSubmodularRetriever",
    "compute_submodular_set_value",
    "gram_schmidt_logdet_gains",
    "temporal_facility_location_gains",
    "UVBF_CACHE_SALT",
    "UVBF_CACHE_SCHEMA_VERSION",
    "UVBFUtilityScorer",
    "VBFDecodeConfig",
    "compute_vbf_token_discrimination_auroc",
    "naive_blind_cad_logprobs",
    "vbf_beam_search_decode",
    "vbf_calibrate_next_token_logprobs",
    "compute_corpus_geometry_stats",
    "run_gate_vbf0_probe",
    "run_vbf_scale_factorial_shootout",
    "select_qb_norm_mmr",
    "select_topk_raw",
]
