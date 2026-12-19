"""UARCap Round-2 Next-Generation Method: `Scale-QDPP` (`Cone-Centered Quality-Weighted L-Ensemble` + `Scale-SetDPO`)."""

from .loo_mbr_optional import (
    build_loo_short_views,
    compute_theorem1_surrogate_comparison,
    pairwise_cider_d_similarity,
    select_pure_consensus_mbr,
)
from .qdpp_model import (
    CorpusGeometryStats,
    ScaleQDPPConfig,
    ScaleQDPPNet,
    compute_pool_local_density_z,
    corpus_cone_center_embeddings,
    qdpp_schur_marginal_gains,
    verify_exact_submodularity_empirical,
)
from .server_runner import (
    SCALE_QDPP_PROTOCOL_VERSION,
    ScaleQDPPServerBudgetPlan,
    assert_strict_source_disjoint_and_unsealed,
    compute_strict_beam5_cache_key,
    estimate_a6000_budget_plan,
    evaluate_all_arms_on_queries,
    source_clustered_paired_bootstrap_ci,
    verify_s4_isolation_receipt_strict,
)
from .set_dpo_trainer import (
    QueryRolloutRecord,
    ScaleSetDPOConfig,
    build_structured_multiscale_slates,
    compute_scale_setdpo_loss,
    source_grouped_oof_model_selection,
    train_scale_setdpo_with_dagger,
)

__all__ = [
    "CorpusGeometryStats",
    "QueryRolloutRecord",
    "SCALE_QDPP_PROTOCOL_VERSION",
    "ScaleQDPPConfig",
    "ScaleQDPPNet",
    "ScaleQDPPServerBudgetPlan",
    "ScaleSetDPOConfig",
    "assert_strict_source_disjoint_and_unsealed",
    "build_loo_short_views",
    "build_structured_multiscale_slates",
    "compute_pool_local_density_z",
    "compute_scale_setdpo_loss",
    "compute_strict_beam5_cache_key",
    "compute_theorem1_surrogate_comparison",
    "corpus_cone_center_embeddings",
    "estimate_a6000_budget_plan",
    "evaluate_all_arms_on_queries",
    "pairwise_cider_d_similarity",
    "qdpp_schur_marginal_gains",
    "select_pure_consensus_mbr",
    "source_clustered_paired_bootstrap_ci",
    "source_grouped_oof_model_selection",
    "train_scale_setdpo_with_dagger",
    "verify_exact_submodularity_empirical",
    "verify_s4_isolation_receipt_strict",
]
