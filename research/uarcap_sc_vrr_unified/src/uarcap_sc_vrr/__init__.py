"""UARCap Unified Retriever-First Package (`SC-VRR + EC-MULD`).

Primary method (pure retriever, ZERO generator-side modification by default):
  - `SCVRRRetrieverTorch`: Scale-Calibrated Visual-Residual Sequential Retriever (`UR-MaxSim`)
  - `ExpansionCompetitionPoolBuilder`: Real nested-corpus (`10K ⊂ 100K ⊂ 500K ⊂ 1.09M`) pool builder
  - `USMIGenerationUtilityScorer`: Separated validity-fixed `U-IDF` vs new `U-SMI (+ H_risk)`
  - `SamePoolBaselineSuite`: Equal-pool, equal-compute strong baselines (`Orig`, `QB-Norm`, `MMR`,
    `EqualParam(w_res=0)`, `TextOnlySetR(w_res=0)`)

Independent optional extensions (explicit opt-in ONLY; NEVER forced into core method):
  - `IntrinsicAttentionVisualGateTorch` (`IA-VBG`, ~162 params) + `UniformRetBiasControlTorch` (1 param)
  - `RLOOLiteCalibrator` (2-sample RLOO Stage-B calibrator)
"""

from .protocol import (
    SC_VRR_PROTOCOL_REVISION,
    SC_VRR_U_SMI_CACHE_SALT,
    load_unified_protocol_lock,
)

__all__ = [
    "SC_VRR_PROTOCOL_REVISION",
    "SC_VRR_U_SMI_CACHE_SALT",
    "load_unified_protocol_lock",
]
