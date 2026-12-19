"""Verified S4 `v2_1_pdqx` Full Cryptographic Seal Asset Chain & Independent Nested Scale-Tier Pool Builder.

Directly closes Production Requirements 3 and 4:
  1. Full Cryptographic S4 Verification (`verify_s4_full_seal_and_load_closure`):
       - Verifies `receipt_pdq_isolation_v2_1_pdqx.json` (or `receipt_pdq_isolation.json`) cryptographic
         `receipt_sha256` seal matching V4.2 `_seal_receipt` (`sha256_json` over unsealed body).
       - Verifies `status == "ISOLATION_VERIFIED"`, `isolation_protocol == "v2_1_pdqx"`,
         `mih_100pct_recall_verified is True`, `validation_passed is True`, `blockers == []`,
         `chain_feasible is True`, `chain_strict_nesting_verified is True`.
       - Opens and SHA256-verifies `full_closure_path` (`pdq_isolation_closure_full.json`) against
         `full_closure_sha256`, verifying `closure_exhausted is True` and extracting exact
         `eligible_for_42a_chain` strong components + `file_sha256` byte-identical deduplication!
         (Fixes the legacy bug where reading `receipt.get("excluded_clip_ids", [])` yielded empty set!)
       - Cross-checks `E_videoufo [N, 512]` row count against `videoufo_brief_ids.txt` AND spot-checks
         `VideoUFO.csv` clip_ids, then constructs component-atomic strictly nested scale tiers
         `10k ⊂ 100k ⊂ 500k ⊂ full_isolated` via deterministic `SHA256("42-A|" + canonical_source_key)`.
  2. Independent Nested Scale-Tier Candidate Retrieval (`IndependentNestedPoolBuilder`):
       - Eliminates the missing-small-pool fallback bug (`len(sm_idx) == 0 -> large_raw`) permanently!
       - Independently retrieves `Top-M_S` strictly within `C_small` AND `Top-M_L` within `C_large`
         (plus optional `Top-M_A` multi-aspect patch-max candidates), strictly asserting `C_small ⊂ C_large`,
         zero query-source leakage, and `n_small_candidates >= min_required_small` (fail-closed!).
  3. Honest Visual-Aspect Pooling (`pool_xclip_spatial_patches_to_aspects`):
       - Pools real server X-CLIP `I [196, 512]` (`14x14` temporally-pooled spatial patches) into `4x4 = 16`
         regional visual aspect vectors (or accepts `[T_w, 512]` temporal tokens when `F_temp` is present),
         with zero mislabeling of spatial grid patches as temporal frames!
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .qdpp_model import CorpusGeometryStats


def sha256_json_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_file_stream(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _hash_42a(canonical_source_key: str) -> str:
    return hashlib.sha256(f"42-A|{canonical_source_key}".encode("utf-8")).hexdigest()


def _normalize_source_token(src: str) -> str:
    s = str(src).strip()
    if "::" in s:
        return s.split("::")[-1].strip()
    return s


@dataclass
class VerifiedS4NestedAssetChain:
    """Cryptographically verified S4 `v2_1_pdqx` isolation chain mapped to exact `E_videoufo` rows."""

    receipt_path: str
    receipt_file_sha256: str
    receipt_seal_sha256: str
    full_closure_path: str
    full_closure_sha256: str
    isolation_protocol: str
    production_eligible: bool
    brief_ids_sha256: str
    e_rows_total: int
    n_eligible_components: int
    n_excluded_components: int
    n_excluded_clips: int
    scale_rows: dict[str, np.ndarray]  # strictly nested: "10k" ⊂ "100k" ⊂ "500k" ⊂ "full_isolated"
    scale_counts: dict[str, int]
    chain_digest: str
    all_clip_ids: list[str]
    clip_id_to_canonical_source: dict[str, str]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "verified": True,
            "receipt_path": self.receipt_path,
            "receipt_file_sha256": self.receipt_file_sha256,
            "receipt_seal_sha256": self.receipt_seal_sha256,
            "full_closure_path": self.full_closure_path,
            "full_closure_sha256": self.full_closure_sha256,
            "isolation_protocol": self.isolation_protocol,
            "production_eligible": self.production_eligible,
            "brief_ids_sha256": self.brief_ids_sha256,
            "e_rows_total": self.e_rows_total,
            "n_eligible_components": self.n_eligible_components,
            "n_excluded_components": self.n_excluded_components,
            "n_excluded_clips": self.n_excluded_clips,
            "scale_counts": dict(self.scale_counts),
            "chain_digest": self.chain_digest,
        }


def verify_s4_receipt_cryptographic_seal(
    receipt_path: str | Path,
    *,
    allowed_protocols: Sequence[str] = ("v2_1_pdqx",),
    require_production_eligible: bool = True,
    closure_override_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify full V4.2 S4 cryptographic seal (`receipt_sha256` + `full_closure_sha256` + status & protocol).

    Fails closed on ANY missing seal, tampered receipt body, unverified MIH recall, protocol mismatch,
    non-empty blockers, missing/tampered `pdq_isolation_closure_full.json`, or non-exhausted closure.
    """
    rp = Path(receipt_path)
    if not rp.exists() or not rp.is_file():
        raise FileNotFoundError(f"S4_ISOLATION_RECEIPT_MISSING: {rp}")
    rec = json.loads(rp.read_text(encoding="utf-8"))

    # 1. Cryptographic seal over unsealed body (exact match to V4.2 `_seal_receipt`)
    recorded_seal = rec.get("receipt_sha256")
    if not recorded_seal or not isinstance(recorded_seal, str):
        raise RuntimeError(f"S4_RECEIPT_UNSEALED: missing cryptographic `receipt_sha256` in {rp}")
    unsealed_body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    computed_seal = sha256_json_canonical(unsealed_body)
    if computed_seal != recorded_seal:
        raise RuntimeError(
            f"S4_RECEIPT_SEAL_TAMPERED: recorded={recorded_seal[:16]} != computed={computed_seal[:16]} in {rp}"
        )

    # 2. Mandatory status, protocol, blockers, validation, MIH, chain invariants
    status = str(rec.get("status", ""))
    if status != "ISOLATION_VERIFIED":
        raise RuntimeError(f"S4_ISOLATION_NOT_VERIFIED: status={status!r}, blockers={rec.get('blockers', [])}")
    proto = str(rec.get("isolation_protocol", ""))
    if proto not in set(allowed_protocols):
        raise RuntimeError(
            f"S4_ISOLATION_PROTOCOL_MISMATCH: got {proto!r}, expected one of {list(allowed_protocols)}"
        )
    blockers = list(rec.get("blockers") or [])
    if blockers:
        raise RuntimeError(f"S4_ISOLATION_HAS_BLOCKERS: {blockers}")
    if rec.get("mih_100pct_recall_verified") is not True:
        raise RuntimeError("S4_MIH_RECALL_NOT_VERIFIED: mih_100pct_recall_verified != True")
    if rec.get("validation_passed") is not True:
        raise RuntimeError("S4_SCIENTIFIC_VALIDATION_NOT_PASSED: validation_passed != True")
    if rec.get("chain_feasible") is not True:
        raise RuntimeError("S4_CHAIN_INFEASIBLE: chain_feasible != True")
    if rec.get("chain_strict_nesting_verified") is not True:
        raise RuntimeError("S4_CHAIN_NESTING_UNVERIFIED: chain_strict_nesting_verified != True")
    prod_elig = bool(rec.get("production_eligible", False))
    if require_production_eligible:
        if not prod_elig:
            raise RuntimeError(
                f"S4_NOT_PRODUCTION_ELIGIBLE: execution_scope={rec.get('execution_scope')!r}, "
                f"production_eligible={prod_elig!r}"
            )
        if rec.get("validation_full_protocol_scale") is not True:
            raise RuntimeError("S4_VALIDATION_NOT_FULL_PROTOCOL_SCALE")

    # 3. Full closure file existence & SHA256 cryptographic link
    c_path_raw = closure_override_path if closure_override_path is not None else rec.get("full_closure_path")
    expected_c_sha = rec.get("full_closure_sha256")
    if not c_path_raw or not expected_c_sha:
        raise RuntimeError("S4_CLOSURE_LINK_MISSING: receipt missing `full_closure_path` or `full_closure_sha256`")
    c_path = Path(str(c_path_raw))
    if not c_path.exists() or not c_path.is_file():
        raise FileNotFoundError(f"S4_FULL_CLOSURE_MISSING: {c_path}")
    actual_c_sha = sha256_file_stream(c_path)
    if actual_c_sha != str(expected_c_sha):
        raise RuntimeError(
            f"S4_FULL_CLOSURE_TAMPERED: expected={str(expected_c_sha)[:16]} != actual={actual_c_sha[:16]}"
        )

    return {
        "verified": True,
        "status": status,
        "isolation_protocol": proto,
        "production_eligible": prod_elig,
        "receipt_path": str(rp.resolve()),
        "receipt_file_sha256": sha256_file_stream(rp),
        "receipt_seal_sha256": recorded_seal,
        "full_closure_path": str(c_path.resolve()),
        "full_closure_sha256": actual_c_sha,
        "receipt": rec,
    }


def verify_s4_full_seal_and_build_nested_chain(
    *,
    receipt_path: str | Path,
    e_rows_total: int,
    videoufo_brief_ids_path: str | Path,
    query_source_ids: Sequence[str] | None = None,
    caption_csv_check_rows: Mapping[int, str] | None = None,
    tier_targets: Sequence[tuple[str, int]] = (("10k", 10_000), ("100k", 100_000), ("500k", 500_000)),
    allowed_protocols: Sequence[str] = ("v2_1_pdqx",),
    require_production_eligible: bool = True,
    closure_override_path: str | Path | None = None,
) -> VerifiedS4NestedAssetChain:
    """Verify full S4 cryptographic seal, load `pdq_isolation_closure_full.json`, verify `E` row alignment,
    and build component-atomic strictly nested scale tiers (`10k ⊂ 100k ⊂ 500k ⊂ full_isolated`).
    """
    seal = verify_s4_receipt_cryptographic_seal(
        receipt_path,
        allowed_protocols=allowed_protocols,
        require_production_eligible=require_production_eligible,
        closure_override_path=closure_override_path,
    )

    ids_p = Path(videoufo_brief_ids_path)
    if not ids_p.exists():
        raise FileNotFoundError(f"VIDEOUFO_BRIEF_IDS_MISSING: {ids_p}")
    all_clip_ids = [ln.strip() for ln in ids_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(all_clip_ids) != int(e_rows_total):
        raise RuntimeError(
            f"E_ROW_MAPPING_MISMATCH: brief_ids={len(all_clip_ids)} != E.shape[0]={int(e_rows_total)}"
        )
    if caption_csv_check_rows:
        for r_idx, csv_cid in caption_csv_check_rows.items():
            if all_clip_ids[int(r_idx)] != str(csv_cid).strip():
                raise RuntimeError(
                    f"E_ROW_CSV_MISMATCH at row {r_idx}: brief_ids={all_clip_ids[int(r_idx)]!r} vs csv={csv_cid!r}"
                )
    clip_to_row = {cid: idx for idx, cid in enumerate(all_clip_ids)}

    full_obj = json.loads(Path(seal["full_closure_path"]).read_text(encoding="utf-8"))
    if str(full_obj.get("isolation_protocol", "")) != seal["isolation_protocol"]:
        raise RuntimeError(
            f"S4_CLOSURE_PROTOCOL_MISMATCH: closure={full_obj.get('isolation_protocol')!r} "
            f"!= receipt={seal['isolation_protocol']!r}"
        )
    closure = full_obj.get("closure")
    if not isinstance(closure, Mapping) or closure.get("closure_exhausted") is not True:
        raise RuntimeError("S4_CLOSURE_NOT_EXHAUSTED: closure_exhausted != True")

    # Protected query source keys (normalized so YT::xxx / CLUSTER::YT::xxx / raw prefix all match!)
    protected_sources: set[str] = set()
    if query_source_ids:
        for qs in query_source_ids:
            raw_s = str(qs).strip()
            if raw_s:
                protected_sources.add(raw_s)
                protected_sources.add(_normalize_source_token(raw_s))

    clip_map = {str(c["clip_id"]): c for c in closure.get("clips", [])}
    clip_to_src: dict[str, str] = {}
    for cid, crec in clip_map.items():
        ckey = str(crec.get("canonical_source_key") or (cid.split(".")[0] if "." in cid else cid))
        clip_to_src[cid] = ckey

    components = list(closure.get("components", []))
    comp_entries: list[dict[str, Any]] = []
    n_excl_comps = 0
    n_excl_clips = 0

    for comp in components:
        mems = [str(m) for m in comp.get("member_clip_ids", [])]
        srcs = [str(s) for s in comp.get("canonical_sources", [])]
        if not comp.get("eligible_for_42a_chain", False):
            n_excl_comps += 1
            n_excl_clips += len(mems)
            continue
        # Fail-closed exclusion if ANY source in this component touches a protected query source
        src_tokens = set()
        for s in srcs:
            src_tokens.add(s)
            src_tokens.add(_normalize_source_token(s))
        if protected_sources and not src_tokens.isdisjoint(protected_sources):
            n_excl_comps += 1
            n_excl_clips += len(mems)
            continue

        # Exact 42-A byte-identical deduplication (keep smallest clip_id per file_sha256)
        by_sha: dict[str, list[str]] = defaultdict(list)
        dedup_cids: list[str] = []
        for cid in sorted(mems):
            if cid not in clip_to_row:
                continue
            crec = clip_map.get(cid, {})
            fsha = crec.get("file_sha256")
            if fsha:
                by_sha[str(fsha)].append(cid)
            else:
                dedup_cids.append(cid)
        for _fsha, cids_same in sorted(by_sha.items()):
            dedup_cids.append(sorted(cids_same)[0])
        dedup_cids = sorted(set(dedup_cids))
        if not dedup_cids:
            continue
        sort_h = min(_hash_42a(s) for s in srcs) if srcs else _hash_42a(dedup_cids[0])
        comp_entries.append(
            {
                "component_id": str(comp.get("component_id", dedup_cids[0])),
                "earliest_42a_hash": sort_h,
                "kept_rows": [int(clip_to_row[cid]) for cid in dedup_cids],
            }
        )

    if not comp_entries:
        raise RuntimeError("S4_ZERO_ELIGIBLE_COMPONENTS: no compliant donor rows mapped to E_videoufo!")

    comp_entries.sort(key=lambda e: (e["earliest_42a_hash"], e["component_id"]))

    # Build strictly nested component-atomic prefixes for each target scale tier
    cum_rows: list[int] = []
    tier_prefix_end: dict[str, int] = {}
    sorted_targets = sorted([(str(n), int(sz)) for n, sz in tier_targets], key=lambda x: x[1])
    for idx, entry in enumerate(comp_entries):
        cum_rows.extend(entry["kept_rows"])
        for tname, tsize in sorted_targets:
            if tname not in tier_prefix_end and len(cum_rows) >= tsize:
                tier_prefix_end[tname] = idx + 1

    scale_rows: dict[str, np.ndarray] = {}
    prev_set: set[int] = set()
    for tname, tsize in sorted_targets:
        p_end = tier_prefix_end.get(tname, len(comp_entries))
        rows_t = sorted({r for e in comp_entries[:p_end] for r in e["kept_rows"]})
        cur_set = set(rows_t)
        if not prev_set.issubset(cur_set):
            raise RuntimeError(f"NESTED_CHAIN_VIOLATION at tier {tname!r}")
        scale_rows[tname] = np.asarray(rows_t, dtype=np.int64)
        prev_set = cur_set

    full_rows = np.asarray(sorted(set(cum_rows)), dtype=np.int64)
    if not prev_set.issubset(set(full_rows.tolist())):
        raise RuntimeError("NESTED_CHAIN_VIOLATION: largest sub-tier is not subset of full_isolated!")
    scale_rows["full_isolated"] = full_rows

    scale_counts = {k: int(len(v)) for k, v in scale_rows.items()}
    digest_payload = {
        "receipt_seal_sha256": seal["receipt_seal_sha256"],
        "full_closure_sha256": seal["full_closure_sha256"],
        "scale_counts": scale_counts,
        "tier_first_last": {
            k: [int(v[0]), int(v[-1])] if len(v) > 0 else [] for k, v in scale_rows.items()
        },
    }
    return VerifiedS4NestedAssetChain(
        receipt_path=seal["receipt_path"],
        receipt_file_sha256=seal["receipt_file_sha256"],
        receipt_seal_sha256=seal["receipt_seal_sha256"],
        full_closure_path=seal["full_closure_path"],
        full_closure_sha256=seal["full_closure_sha256"],
        isolation_protocol=seal["isolation_protocol"],
        production_eligible=seal["production_eligible"],
        brief_ids_sha256=sha256_file_stream(ids_p),
        e_rows_total=int(e_rows_total),
        n_eligible_components=len(comp_entries),
        n_excluded_components=n_excl_comps,
        n_excluded_clips=n_excl_clips,
        scale_rows=scale_rows,
        scale_counts=scale_counts,
        chain_digest=sha256_json_canonical(digest_payload),
        all_clip_ids=all_clip_ids,
        clip_id_to_canonical_source=clip_to_src,
    )


# ---------------------------------------------------------------------------
# Visual Aspect Pooling from Real Server X-CLIP I [196, 512]
# ---------------------------------------------------------------------------

def pool_xclip_spatial_patches_to_aspects(
    I_patches: np.ndarray | torch.Tensor,  # [196, D] spatial grid OR [T_w, D] temporal windows
    q_global: np.ndarray | torch.Tensor | None = None,
    *,
    grid_out: int = 4,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Pool real server X-CLIP `I [196, 512]` (14x14 spatial patches) into `4x4 = 16` regional visual aspects.

    If input is already small (`P <= 32`, e.g. temporal windows `F_temp [16, 512]` or pre-pooled aspects),
    returns L2-normalized vectors directly without distortion!
    Returns `(aspect_embs [P_a, D], aspect_weights [P_a], aspect_mode)`.
    """
    arr = I_patches.detach().cpu().numpy() if isinstance(I_patches, torch.Tensor) else np.asarray(I_patches)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty visual aspects [P, D], got {arr.shape}")
    P, D = int(arr.shape[0]), int(arr.shape[1])

    side = int(round(math.sqrt(P)))
    if P >= 64 and side * side == P:
        # Spatial grid (e.g. 14x14 = 196 from real X-CLIP faithful_v2) -> adaptive avg pool to grid_out x grid_out
        t = torch.from_numpy(arr.reshape(side, side, D).transpose(2, 0, 1)).unsqueeze(0)  # [1, D, H, W]
        pooled = F.adaptive_avg_pool2d(t, (int(grid_out), int(grid_out)))  # [1, D, g, g]
        aspects = pooled.squeeze(0).permute(1, 2, 0).reshape(int(grid_out) * int(grid_out), D).numpy()
        mode = f"spatial_grid_{side}x{side}_to_{grid_out}x{grid_out}"
    else:
        aspects = arr.copy()
        mode = f"direct_aspects_{P}"

    norms = np.linalg.norm(aspects, axis=1, keepdims=True)
    aspects = (aspects / np.maximum(norms, 1e-12)).astype(np.float32)

    # Mildly up-weight visually salient regions that deviate from global mean while staying strictly nonnegative
    if q_global is not None and aspects.shape[0] > 1:
        q = q_global.detach().cpu().numpy() if isinstance(q_global, torch.Tensor) else np.asarray(q_global)
        q = np.asarray(q, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        # Keep weights bounded in [0.75, 1.25] around uniform so no single outlier patch dominates
        cos_q = aspects @ q
        dev = np.clip(1.0 - cos_q, 0.0, 1.0)
        w = 0.75 + 0.50 * (dev / max(float(dev.max()), 1e-6))
        weights = (w / float(w.sum())).astype(np.float32)
    else:
        weights = np.full((aspects.shape[0],), 1.0 / float(aspects.shape[0]), dtype=np.float32)

    return aspects, weights, mode


# ---------------------------------------------------------------------------
# Independent Nested Scale-Tier Candidate Pool Builder (Fixes Item 3!)
# ---------------------------------------------------------------------------

@dataclass
class NestedScaleCandidatePool:
    """Per-query candidate pool with guaranteed independent small-tier AND target-scale retrieval."""

    video_id: str
    source_id: str
    target_scale_name: str
    small_scale_name: str
    global_e_rows: list[int]          # [M] global row indices in E_videoufo
    captions: list[str]               # [M]
    cap_tokens: np.ndarray            # [M] float32 Vicuna token counts
    pool_embs_unit: np.ndarray        # [M, D] float32 L2-normalized
    z_hub: np.ndarray                 # [M] float32 standardized hubness within pool
    z_dens: np.ndarray                # [M] float32 local density z-score within pool
    is_small_mask: np.ndarray         # [M] bool: True iff global_e_row in C_small
    small_only_local_top: list[int]   # Exact independent Top-M_S local indices inside C_small!
    origin_tags: list[str]            # "small_independent" | "large_top" | "visual_aspect_deep"
    mu_corpus_unit: np.ndarray        # [D] global CLIP cone axis of target scale
    visual_aspects: np.ndarray | None # [P_a, D] pooled visual aspects
    aspect_weights: np.ndarray | None # [P_a]
    aspect_mode: str = "none"


def fit_scale_geometry_stats_chunked(
    *,
    E_source: np.ndarray,                 # [N_total, D] memmap (FP16 or FP32)
    active_rows: np.ndarray,              # [N_active] int64 sorted global E row indices
    query_bank_unit: np.ndarray,          # [N_q, D] strictly train_512 queries ONLY!
    top_q: int = 20,
    chunk_size: int = 65536,
    device: str = "cpu",
    ledger: Any | None = None,
) -> tuple[CorpusGeometryStats, dict[int, int]]:
    """Bounded-memory chunked `CorpusGeometryStats` strictly over `active_rows` (returns stats + row->loc map).

    Never allocates `[N_total, N_q]` in RAM/VRAM and NEVER touches sealed test queries!
    """
    t0 = time.perf_counter()
    act = np.asarray(active_rows, dtype=np.int64)
    N_act = int(len(act))
    D = int(E_source.shape[1])
    dev = torch.device(device)

    Q_np = np.asarray(query_bank_unit, dtype=np.float32)
    Q_t = F.normalize(torch.as_tensor(Q_np, dtype=torch.float32, device=dev), dim=-1)
    nq = int(Q_t.shape[0])
    tq = min(max(1, int(top_q)), nq)

    sum_e = np.zeros(D, dtype=np.float64)
    hub_scores = np.empty(N_act, dtype=np.float32)
    for st in range(0, N_act, int(chunk_size)):
        ed = min(N_act, st + int(chunk_size))
        rows = act[st:ed]
        blk = F.normalize(torch.as_tensor(np.asarray(E_source[rows], dtype=np.float32), device=dev), dim=-1)
        sum_e += blk.sum(dim=0).detach().cpu().numpy().astype(np.float64)
        sims = torch.matmul(blk, Q_t.T)  # [chunk, N_q]
        if tq < nq:
            top_v = torch.topk(sims, k=tq, dim=1).values
            hub_scores[st:ed] = top_v.mean(dim=1).detach().cpu().numpy().astype(np.float32)
        else:
            hub_scores[st:ed] = sims.mean(dim=1).detach().cpu().numpy().astype(np.float32)

    mu = sum_e / max(1, N_act)
    mu_norm = float(np.linalg.norm(mu))
    mu_unit = (mu / mu_norm).astype(np.float32) if mu_norm > 1e-12 else np.zeros(D, dtype=np.float32)
    stats = CorpusGeometryStats(
        mu_corpus_unit=mu_unit,
        hub_mean_bank=hub_scores,
        hub_global_mean=float(hub_scores.mean()) if N_act > 0 else 0.0,
        hub_global_std=float(hub_scores.std()) + 1e-6 if N_act > 0 else 1.0,
        n_corpus=N_act,
        n_query_bank=nq,
    )
    row_to_loc = {int(r): i for i, r in enumerate(act.tolist())}
    dt = time.perf_counter() - t0
    if ledger is not None and hasattr(ledger, "record_xclip_op"):
        vram = float(torch.cuda.max_memory_allocated(dev) / float(1024**3)) if (dev.type == "cuda" and torch.cuda.is_available()) else 0.0
        ledger.record_xclip_op(full_scan=True, gpu_sec=dt, peak_vram_gib=vram)
    return stats, row_to_loc


class IndependentNestedPoolBuilder:
    """Chunked retrieval builder guaranteeing genuinely independent small-tier & target-scale candidates.

    Fixes Item 3 permanently:
      - `small_active_rows` is retrieved INDEPENDENTLY (never hoping small rows appear inside top-64 of 1.09M!).
      - Enforces strict nesting `small_active_rows ⊆ target_active_rows` (when `small_active_rows` is given).
      - Fails closed (`RuntimeError("INSUFFICIENT_INDEPENDENT_SMALL_CANDIDATES")`) if fewer than
        `min_required_small` (default 5) valid non-self small-tier candidates exist!
    """

    def __init__(
        self,
        *,
        m_small: int = 24,
        m_large: int = 48,
        m_aspect: int = 16,
        max_pool_size: int = 88,
        min_required_small: int = 5,
        chunk_size: int = 65536,
        device: str = "cpu",
    ) -> None:
        self.m_small = max(5, int(m_small))
        self.m_large = max(7, int(m_large))
        self.m_aspect = max(0, int(m_aspect))
        self.max_pool_size = max(self.m_small + 7, int(max_pool_size))
        self.min_required_small = max(1, int(min_required_small))
        self.chunk_size = max(256, int(chunk_size))
        self.device = torch.device(device)

    @torch.no_grad()
    def build_pool_for_query(
        self,
        *,
        video_id: str,
        source_id: str,
        q_unit: np.ndarray,
        E_source: np.ndarray,
        target_active_rows: np.ndarray,
        target_scale_name: str,
        target_geom: CorpusGeometryStats,
        target_row_to_loc: Mapping[int, int],
        caption_lookup_fn: Callable[[int], str],
        token_len_fn: Callable[[str], float],
        small_active_rows: np.ndarray | None = None,
        small_scale_name: str = "none",
        clip_source_lookup_fn: Callable[[int], str] | None = None,
        I_patches: np.ndarray | None = None,
        aspect_grid_out: int = 4,
        ledger: Any | None = None,
    ) -> NestedScaleCandidatePool:
        t0 = time.perf_counter()
        target_act = np.asarray(target_active_rows, dtype=np.int64)
        q_src_raw = str(source_id).strip()
        q_src_norm = _normalize_source_token(q_src_raw)

        small_set: set[int] = set()
        if small_active_rows is not None:
            small_arr = np.asarray(small_active_rows, dtype=np.int64)
            small_set = set(int(r) for r in small_arr.tolist())
            if not small_set.issubset(target_row_to_loc.keys()):
                raise ValueError(
                    f"NESTED_CHAIN_VIOLATION: small tier {small_scale_name!r} is NOT a subset of "
                    f"target tier {target_scale_name!r}!"
                )

        q_np = np.asarray(q_unit, dtype=np.float32)
        q_t = F.normalize(torch.as_tensor(q_np, dtype=torch.float32, device=self.device), dim=-1)

        aspects_np: np.ndarray | None = None
        aspect_w_np: np.ndarray | None = None
        aspect_mode = "none"
        aspects_t: torch.Tensor | None = None
        if I_patches is not None and len(I_patches) > 0:
            aspects_np, aspect_w_np, aspect_mode = pool_xclip_spatial_patches_to_aspects(
                I_patches, q_np, grid_out=aspect_grid_out
            )
            aspects_t = torch.as_tensor(aspects_np, dtype=torch.float32, device=self.device)

        def _merge_top(cur_v: torch.Tensor, cur_r: torch.Tensor, new_v: torch.Tensor, new_r: torch.Tensor, k_keep: int):
            if new_v.numel() == 0:
                return cur_v, cur_r
            ck = min(int(k_keep), int(new_v.numel()))
            tv, ti = torch.topk(new_v, k=ck)
            av = torch.cat([cur_v, tv])
            ar = torch.cat([cur_r, new_r[ti]])
            fv, fi = torch.topk(av, k=min(int(k_keep), int(av.numel())))
            return fv, ar[fi]

        s_vals = torch.empty((0,), dtype=torch.float32, device=self.device)
        s_rows = torch.empty((0,), dtype=torch.long, device=self.device)
        l_vals = torch.empty((0,), dtype=torch.float32, device=self.device)
        l_rows = torch.empty((0,), dtype=torch.long, device=self.device)
        a_vals = torch.empty((0,), dtype=torch.float32, device=self.device)
        a_rows = torch.empty((0,), dtype=torch.long, device=self.device)

        N_act = int(len(target_act))
        for st in range(0, N_act, self.chunk_size):
            ed = min(N_act, st + self.chunk_size)
            rows_np = target_act[st:ed]
            if clip_source_lookup_fn is not None:
                valid_mask = np.array(
                    [
                        _normalize_source_token(clip_source_lookup_fn(int(r))) != q_src_norm
                        and str(clip_source_lookup_fn(int(r))).strip() != q_src_raw
                        for r in rows_np
                    ],
                    dtype=bool,
                )
            else:
                valid_mask = np.ones((ed - st,), dtype=bool)
            if not bool(valid_mask.any()):
                continue
            rows_v = rows_np[valid_mask]
            ec = F.normalize(torch.as_tensor(np.asarray(E_source[rows_v], dtype=np.float32), device=self.device), dim=-1)
            r_t = torch.as_tensor(rows_v, dtype=torch.long, device=self.device)
            g_sim = torch.matmul(ec, q_t)

            l_vals, l_rows = _merge_top(l_vals, l_rows, g_sim, r_t, self.m_large)

            if small_set:
                in_sm_np = np.array([int(r) in small_set for r in rows_v], dtype=bool)
                if bool(in_sm_np.any()):
                    in_sm_t = torch.as_tensor(in_sm_np, dtype=torch.bool, device=self.device)
                    s_vals, s_rows = _merge_top(s_vals, s_rows, g_sim[in_sm_t], r_t[in_sm_t], self.m_small)

            if aspects_t is not None and self.m_aspect > 0:
                a_max = torch.matmul(ec, aspects_t.T).max(dim=1).values
                a_vals, a_rows = _merge_top(a_vals, a_rows, a_max, r_t, self.m_aspect)

        # Fail-closed check: independent small-tier retrieval MUST find >= min_required_small candidates!
        s_row_list = [int(r) for r in s_rows.tolist()]
        if small_active_rows is not None and len(s_row_list) < self.min_required_small:
            raise RuntimeError(
                f"INSUFFICIENT_INDEPENDENT_SMALL_CANDIDATES for {video_id}: found {len(s_row_list)} "
                f"< min_required_small={self.min_required_small} in small tier {small_scale_name!r}!"
            )

        # Assemble deduplicated union: ALL independent small incumbents included FIRST so they can never be truncated!
        chosen_rows: list[int] = []
        origin_tags: list[str] = []
        seen: set[int] = set()
        for r in s_row_list:
            if r not in seen and len(chosen_rows) < self.max_pool_size:
                seen.add(r)
                chosen_rows.append(r)
                origin_tags.append("small_independent")
        for r in [int(x) for x in l_rows.tolist()]:
            if r not in seen and len(chosen_rows) < self.max_pool_size:
                seen.add(r)
                chosen_rows.append(r)
                origin_tags.append("large_top")
        for r in [int(x) for x in a_rows.tolist()]:
            if r not in seen and len(chosen_rows) < self.max_pool_size:
                seen.add(r)
                chosen_rows.append(r)
                origin_tags.append("visual_aspect_deep")

        if len(chosen_rows) < 7:
            raise RuntimeError(f"INSUFFICIENT_CANDIDATE_POOL for {video_id}: got {len(chosen_rows)} < 7")

        pool_embs = np.asarray(E_source[chosen_rows], dtype=np.float32)
        pool_embs = pool_embs / np.maximum(np.linalg.norm(pool_embs, axis=1, keepdims=True), 1e-12)
        loc_indices = [int(target_row_to_loc[r]) for r in chosen_rows]
        z_hub = target_geom.pool_z_hub(loc_indices)

        # Local within-pool density z-score
        G = pool_embs @ pool_embs.T
        np.fill_diagonal(G, -1.0)
        kn = min(5, max(1, len(chosen_rows) - 1))
        top_k_nbr = np.sort(G, axis=1)[:, -kn:].mean(axis=1)
        sd_d = float(top_k_nbr.std())
        z_dens = (
            ((top_k_nbr - float(top_k_nbr.mean())) / (sd_d + 1e-6)).astype(np.float32)
            if sd_d > 1e-6
            else np.zeros(len(chosen_rows), dtype=np.float32)
        )

        caps = [str(caption_lookup_fn(r)) for r in chosen_rows]
        ctok = np.asarray([max(1.0, float(token_len_fn(c))) for c in caps], dtype=np.float32)
        is_sm_mask = np.asarray([r in small_set for r in chosen_rows], dtype=bool)
        row_to_local = {r: i for i, r in enumerate(chosen_rows)}
        small_only_local_top = [int(row_to_local[r]) for r in s_row_list if r in row_to_local]

        dt = time.perf_counter() - t0
        if ledger is not None and hasattr(ledger, "record_xclip_op"):
            vram = float(torch.cuda.max_memory_allocated(self.device) / float(1024**3)) if (self.device.type == "cuda" and torch.cuda.is_available()) else 0.0
            ledger.record_xclip_op(full_scan=False, gpu_sec=dt, peak_vram_gib=vram)

        return NestedScaleCandidatePool(
            video_id=str(video_id),
            source_id=str(source_id),
            target_scale_name=str(target_scale_name),
            small_scale_name=str(small_scale_name),
            global_e_rows=chosen_rows,
            captions=caps,
            cap_tokens=ctok,
            pool_embs_unit=pool_embs.astype(np.float32),
            z_hub=z_hub.astype(np.float32),
            z_dens=z_dens.astype(np.float32),
            is_small_mask=is_sm_mask,
            small_only_local_top=small_only_local_top,
            origin_tags=origin_tags,
            mu_corpus_unit=target_geom.mu_corpus_unit.astype(np.float32),
            visual_aspects=aspects_np,
            aspect_weights=aspect_w_np,
            aspect_mode=aspect_mode,
        )
