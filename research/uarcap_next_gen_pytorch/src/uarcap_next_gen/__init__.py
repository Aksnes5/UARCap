"""UARCap Next-Generation PyTorch Implementation Package (U-IDF, SC-VRSS, VV-ABG).

Production-ready PyTorch modules plugging directly into verified server X-CLIP, EVCap,
Vicuna-7B-v1.3, and Q-Former interfaces without touching V4.2 frozen protocols.
"""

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
    "assert_not_sealed_video_ids",
    "audit_server_assets",
    "load_protocol_lock",
    "load_server_asset_audit",
]
