"""UARCap Next-Generation PyTorch Implementation Package (U-IDF, SC-VRSS, VV-ABG).

Production-ready PyTorch modules plugging directly into verified server X-CLIP, EVCap,
Vicuna-7B-v1.3, and Q-Former interfaces without touching V4.2 frozen protocols.
"""

from .cohort_builder import (
    build_gate0_compliant_cohort,
    extract_source_isolated_splits,
    select_canonical_one_video_per_source,
    validate_gate0_cohort_strict,
    verify_media_isolation_and_e_row_mapping,
)
from .gate2_runner import (
    REPLUGNLLQueryAdapterTorch,
    run_gate2_retriever_shootout,
    select_captions_with_gate2_arm,
    source_clustered_paired_bootstrap,
)
from .gate3_runner import run_gate3_vv_abg_audit
from .gpu_ledger import (
    PersistentGPUBudgetLedger,
    create_gate_authorization_payload,
    load_and_verify_gpu_authorization,
)
from .protocol_lock import (
    PROTOCOL_LOCK_PATH,
    SERVER_ASSET_AUDIT_PATH,
    assert_not_sealed_video_ids,
    audit_server_assets,
    load_protocol_lock,
    load_server_asset_audit,
)

__all__ = [
    "PROTOCOL_LOCK_PATH",
    "SERVER_ASSET_AUDIT_PATH",
    "PersistentGPUBudgetLedger",
    "REPLUGNLLQueryAdapterTorch",
    "assert_not_sealed_video_ids",
    "audit_server_assets",
    "build_gate0_compliant_cohort",
    "create_gate_authorization_payload",
    "extract_source_isolated_splits",
    "load_and_verify_gpu_authorization",
    "load_protocol_lock",
    "load_server_asset_audit",
    "run_gate2_retriever_shootout",
    "run_gate3_vv_abg_audit",
    "select_canonical_one_video_per_source",
    "select_captions_with_gate2_arm",
    "source_clustered_paired_bootstrap",
    "validate_gate0_cohort_strict",
    "verify_media_isolation_and_e_row_mapping",
]
