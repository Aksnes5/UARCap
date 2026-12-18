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

from .beam5_cache import (
    BEAM5_GEN_CACHE_SCHEMA,
    Beam5CacheIdentity,
    PersistentBeam5GenerationCache,
)
from .protocol import (
    SC_VRR_PROTOCOL_REVISION,
    SC_VRR_U_SMI_CACHE_SALT,
    load_unified_protocol_lock,
)
from .sc_vrr_model import (
    SC_VRR_ARM_SPECS,
    UNIFIED_ALL_ARMS,
    UNIFIED_LEARNED_ARMS,
    UNIFIED_ZERO_PARAM_ARMS,
)

__all__ = [
    "BEAM5_GEN_CACHE_SCHEMA",
    "Beam5CacheIdentity",
    "PersistentBeam5GenerationCache",
    "SC_VRR_ARM_SPECS",
    "SC_VRR_PROTOCOL_REVISION",
    "SC_VRR_U_SMI_CACHE_SALT",
    "UNIFIED_ALL_ARMS",
    "UNIFIED_LEARNED_ARMS",
    "UNIFIED_ZERO_PARAM_ARMS",
    "load_unified_protocol_lock",
]
