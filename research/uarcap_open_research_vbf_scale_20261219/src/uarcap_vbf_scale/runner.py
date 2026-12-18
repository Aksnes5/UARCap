"""Crash-Resumable `Gate VBF-0` Falsification Probe & 2x2 Factorial (`SR-Net` x `VBF-Decode`) Runner.

Enforces ALL hard scientific and engineering invariants established in UARCap V4.2 / V5 / SC-VRR:
  1. Zero sealed test leakage (`assert_not_sealed_video_ids` + explicit train/dev source disjointness).
  2. Strict nested corpus verification (`small_active_rows` subset of `large_active_rows`).
  3. Separated GPU backward ledger (`physical_llm_backward_steps == 0` strictly; every single `SR-Net`
     `loss.backward()` accounted via `reserve_retriever_backward_step` / `record_retriever_backward_completion`
     with pre/post VRAM checks and atomic failure flush).
  4. Crash-resumable epoch checkpoints (`sr_net_inprogress.pt`) saving model, optimizer, torch RNG, and
     numpy RNG states so interruptions resume cleanly from the next epoch without resetting budget.
  5. Source-clustered paired bootstrap (`n_boot=10,000` default) across main effects, strong zero-param
     `qb_norm_mmr` comparator, and Corpus-Scaling Difference-in-Differences (`small -> large`).
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_RESEARCH_ROOT = Path(__file__).resolve().parents[3]
_V5_SRC = _RESEARCH_ROOT / "uarcap_next_gen_pytorch" / "src"
if str(_V5_SRC) not in sys.path:
    sys.path.insert(0, str(_V5_SRC))

from uarcap_next_gen.gate2_runner import source_clustered_paired_bootstrap  # noqa: E402
from uarcap_next_gen.gpu_ledger import PersistentGPUBudgetLedger  # noqa: E402
from uarcap_next_gen.protocol_lock import (  # noqa: E402
    assert_not_sealed_video_ids,
    atomic_write_json,
    sha256_json,
    utc_now_iso,
)
from uarcap_next_gen.server_loaders import safe_torch_load  # noqa: E402
from uarcap_next_gen.u_idf_scorer import EVCapPromptBuilder  # noqa: E402

from .sr_net import SRNetConfig, ScaleRobustSubmodularRetriever
from .u_vbf_scorer import UVBFUtilityScorer
from .vbf_decoder import (
    VBFDecodeConfig,
    compute_vbf_token_discrimination_auroc,
    vbf_beam_search_decode,
)

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "of", "in", "on", "at",
        "to", "for", "with", "by", "from", "and", "or", "as", "into", "over", "about", "while", "this",
        "that", "it", "its", "his", "her", "their", "he", "she", "they", "up", "down", "out", "off",
        "through", "there", "here", "some", "other", "video", "clip", "shows", "showing", "scene",
    }
)


def _cur_cuda_vram_gib() -> float:
    if torch.cuda.is_available():
        try:
            return float(torch.cuda.max_memory_allocated() / (1024.0 ** 3))
        except Exception:
            return 0.0
    return 0.0


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(str(text)) if len(w) >= 3 and w.lower() not in _STOPWORDS}


def _caption_word_len(text: str) -> int:
    return len(_WORD_RE.findall(str(text)))


def _encode_content_token_set(tokenizer: Any, texts: Sequence[str]) -> set[int]:
    special = {
        t
        for t in (
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "unk_token_id", None),
            13,
            29871,
            29889,
            29892,
        )
        if t is not None
    }
    toks: set[int] = set()
    for tx in texts:
        enc = tokenizer(" ".join(str(tx).splitlines()).strip(), add_special_tokens=False)
        ids = enc["input_ids"] if isinstance(enc, Mapping) else enc.input_ids
        if torch.is_tensor(ids):
            ids = ids.view(-1).tolist()
        for tid in ids:
            ti = int(tid)
            if ti not in special:
                toks.add(ti)
    return toks


def compute_corpus_geometry_stats(
    E_active: np.ndarray,  # [N_act, D]
    query_bank: np.ndarray,  # [Q, D]
    captions_active: Sequence[str],
    *,
    l_ref: float = 11.0,
    top_q_hub: int = 32,
    top_r_density: int = 16,
    chunk_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(hubness_z, density_z, excess_len)` for an active corpus in bounded memory."""
    N = int(E_active.shape[0])
    if N == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, empty

    E_f = np.asarray(E_active, dtype=np.float32)
    E_norm = E_f / np.maximum(np.linalg.norm(E_f, axis=1, keepdims=True), 1e-8)
    Q_f = np.asarray(query_bank, dtype=np.float32)
    Q_norm = Q_f / np.maximum(np.linalg.norm(Q_f, axis=1, keepdims=True), 1e-8)

    # 1. Query-bank hubness: mean top-K similarity across training query bank
    k_q = min(max(1, int(top_q_hub)), int(Q_norm.shape[0]))
    hub_raw = np.empty((N,), dtype=np.float32)
    for st in range(0, N, int(chunk_size)):
        ed = min(N, st + int(chunk_size))
        sims = E_norm[st:ed] @ Q_norm.T  # [chunk, Q]
        if k_q < sims.shape[1]:
            part = np.partition(sims, sims.shape[1] - k_q, axis=1)[:, -k_q:]
        else:
            part = sims
        hub_raw[st:ed] = part.mean(axis=1)
    hub_z = (hub_raw - float(hub_raw.mean())) / max(float(hub_raw.std()), 1e-6)

    # 2. Local corpus density proxy via deterministic anchor subsample (O(N * A) bounded memory)
    n_anchors = min(N, 512)
    rng = np.random.default_rng(20261219)
    anchor_idx = rng.choice(N, size=n_anchors, replace=False) if N > n_anchors else np.arange(N)
    A_norm = E_norm[anchor_idx]  # [A, D]
    k_d = min(max(1, int(top_r_density)), n_anchors)
    dens_raw = np.empty((N,), dtype=np.float32)
    for st in range(0, N, int(chunk_size)):
        ed = min(N, st + int(chunk_size))
        sims = E_norm[st:ed] @ A_norm.T
        if k_d < sims.shape[1]:
            part = np.partition(sims, sims.shape[1] - k_d, axis=1)[:, -k_d:]
        else:
            part = sims
        dens_raw[st:ed] = part.mean(axis=1)
    dens_z = (dens_raw - float(dens_raw.mean())) / max(float(dens_raw.std()), 1e-6)

    # 3. Excess length penalty: max(0, log(word_len / l_ref))
    exc = np.empty((N,), dtype=np.float32)
    inv_lref = 1.0 / max(float(l_ref), 1.0)
    for i, cap in enumerate(captions_active):
        wlen = max(1, _caption_word_len(cap))
        exc[i] = max(0.0, math.log(float(wlen) * inv_lref))

    return hub_z.astype(np.float32), dens_z.astype(np.float32), exc.astype(np.float32)


def select_topk_raw(
    q_global: np.ndarray,
    E_source: np.ndarray,
    active_rows: np.ndarray,
    *,
    k: int = 5,
    chunk_size: int = 65536,
) -> list[int]:
    """Exact original cosine top-k retrieval over `active_rows`."""
    q = np.asarray(q_global, dtype=np.float32)
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    act = np.asarray(active_rows, dtype=np.int64)
    N = int(len(act))
    k_eff = min(int(k), N)
    if k_eff <= 0:
        return []

    best_scores = np.empty((0,), dtype=np.float32)
    best_rows = np.empty((0,), dtype=np.int64)
    for st in range(0, N, int(chunk_size)):
        ed = min(N, st + int(chunk_size))
        rows = act[st:ed]
        ec = np.asarray(E_source[rows], dtype=np.float32)
        ec = ec / np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-8)
        sc = ec @ q
        ck = min(k_eff, len(sc))
        idx = np.argpartition(sc, len(sc) - ck)[-ck:]
        all_s = np.concatenate([best_scores, sc[idx]])
        all_r = np.concatenate([best_rows, rows[idx]])
        if len(all_s) > k_eff:
            top = np.argpartition(all_s, len(all_s) - k_eff)[-k_eff:]
            best_scores = all_s[top]
            best_rows = all_r[top]
        else:
            best_scores = all_s
            best_rows = all_r

    order = np.argsort(-best_scores)
    return [int(best_rows[i]) for i in order]


def select_qb_norm_mmr(
    q_global: np.ndarray,
    E_source: np.ndarray,
    active_rows: np.ndarray,
    hubness_z_active: np.ndarray,
    *,
    k: int = 5,
    pool_m: int = 128,
    alpha_h: float = 0.15,
    mmr_lambda: float = 0.65,
    chunk_size: int = 65536,
) -> list[int]:
    """Strong zero-param comparator: query-bank hubness calibration + pairwise MMR diversification."""
    q = np.asarray(q_global, dtype=np.float32)
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    act = np.asarray(active_rows, dtype=np.int64)
    N = int(len(act))
    m_eff = min(int(pool_m), N)
    k_eff = min(int(k), m_eff)
    if k_eff <= 0:
        return []

    top_s = np.empty((0,), dtype=np.float32)
    top_loc = np.empty((0,), dtype=np.int64)
    for st in range(0, N, int(chunk_size)):
        ed = min(N, st + int(chunk_size))
        rows = act[st:ed]
        ec = np.asarray(E_source[rows], dtype=np.float32)
        ec = ec / np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-8)
        sc = (ec @ q) - float(alpha_h) * hubness_z_active[st:ed]
        ck = min(m_eff, len(sc))
        idx = np.argpartition(sc, len(sc) - ck)[-ck:]
        all_s = np.concatenate([top_s, sc[idx]])
        all_l = np.concatenate([top_loc, np.arange(st, ed, dtype=np.int64)[idx]])
        if len(all_s) > m_eff:
            keep = np.argpartition(all_s, len(all_s) - m_eff)[-m_eff:]
            top_s = all_s[keep]
            top_loc = all_l[keep]
        else:
            top_s = all_s
            top_loc = all_l

    ord_p = np.argsort(-top_s)
    pool_locs = top_loc[ord_p]
    pool_rows = act[pool_locs]
    pool_rel = top_s[ord_p]
    E_pool = np.asarray(E_source[pool_rows], dtype=np.float32)
    E_pool = E_pool / np.maximum(np.linalg.norm(E_pool, axis=1, keepdims=True), 1e-8)
    sim_mat = E_pool @ E_pool.T

    selected: list[int] = []
    used: set[int] = set()
    for _ in range(k_eff):
        best_i = -1
        best_val = -1e18
        for i in range(len(pool_rows)):
            if i in used:
                continue
            red = max((float(sim_mat[i, j]) for j in selected), default=0.0)
            val = float(mmr_lambda) * float(pool_rel[i]) - (1.0 - float(mmr_lambda)) * red
            if val > best_val:
                best_val = val
                best_i = i
        selected.append(best_i)
        used.add(best_i)
    return [int(pool_rows[i]) for i in selected]


def _lex_audit(
    preds_by_vid: Mapping[str, str],
    refs_by_vid: Mapping[str, Sequence[str]],
    vids: Sequence[str],
) -> dict[str, float]:
    word_lens: list[int] = []
    ref_recalls: list[float] = []
    zero_ref_rates: list[float] = []
    for vid in vids:
        pred = str(preds_by_vid.get(vid, ""))
        word_lens.append(_caption_word_len(pred))
        pw = _content_words(pred)
        ref_union: set[str] = set()
        ref_counts: dict[str, int] = {}
        for r in refs_by_vid.get(vid, ()):
            rw = _content_words(r)
            ref_union.update(rw)
            for w in rw:
                ref_counts[w] = ref_counts.get(w, 0) + 1
        core_ref = {w for w, c in ref_counts.items() if c >= 2} or ref_union
        if core_ref:
            ref_recalls.append(len(pw & core_ref) / float(len(core_ref)))
        if pw:
            zero_ref_rates.append(len(pw - ref_union) / float(len(pw)))
    return {
        "mean_word_len": round(float(np.mean(word_lens)) if word_lens else 0.0, 4),
        "core_ref_recall": round(float(np.mean(ref_recalls)) if ref_recalls else 0.0, 6),
        "zero_ref_intrusion_rate": round(float(np.mean(zero_ref_rates)) if zero_ref_rates else 0.0, 6),
    }


def run_gate_vbf0_probe(
    *,
    llama_model: torch.nn.Module,
    tokenizer: Any,
    prompt_builder: EVCapPromptBuilder,
    scorer_fn: Callable[[Mapping[str, str], Mapping[str, Sequence[str]]], Mapping[str, float]],
    probe_videos: Sequence[Mapping[str, Any]],
    mean_visual_embeds: torch.Tensor,
    vbf_cfg: VBFDecodeConfig | None = None,
    ledger: PersistentGPUBudgetLedger | None = None,
    output_dir: str | Path,
    auroc_threshold: float = 0.70,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """15-Minute Zero-Training Falsification Gate (`Gate VBF-0`):
      1. Measures real token-level `VBF` AUROC separating retrieved ground-truth hits vs 0-ref intrusions.
      2. Measures paired `VBF-Decode` vs standard decoding CIDEr & verbosity change on identical retrieved sets.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vids = [str(v["video_id"]) for v in probe_videos]
    assert_not_sealed_video_ids(vids, context="run_gate_vbf0_probe")

    cfg_vbf = vbf_cfg or VBFDecodeConfig()
    cfg_std = VBFDecodeConfig(**{**cfg_vbf.to_dict(), "disabled_passthrough": True})

    pos_vbfs: list[float] = []
    neg_vbfs: list[float] = []
    preds_std: dict[str, str] = {}
    preds_vbf: dict[str, str] = {}
    refs_map: dict[str, list[str]] = {}
    source_ids: list[str] = []

    p_m0 = prompt_builder.build(mean_visual_embeds, []).prompt_embeds

    for item in probe_videos:
        vid = str(item["video_id"])
        src = str(item.get("source_id", vid))
        vis = item["visual_embeds"]
        ev_caps = [str(c) for c in item["retrieved_captions"]]
        refs = [str(r) for r in item["references"]]
        refs_map[vid] = refs
        source_ids.append(src)

        p_vs = prompt_builder.build(vis, ev_caps).prompt_embeds
        p_v0 = prompt_builder.build(vis, []).prompt_embeds

        # Standard decode WITH VBF tracing (measures exact VBF of every generated token!)
        if ledger is not None:
            ledger.reserve_beam5_decode()
        t0 = time.perf_counter()
        res_std = vbf_beam_search_decode(
            llama_model,
            tokenizer,
            prompt_embeds_vs=p_vs,
            prompt_embeds_v0=p_v0,
            prompt_embeds_m0=p_m0,
            cfg=cfg_std,
            record_token_traces=True,
        )
        if ledger is not None:
            ledger.record_beam5_completion(time.perf_counter() - t0, peak_vram_gib=_cur_cuda_vram_gib())
        preds_std[vid] = res_std["caption"]

        ret_tok_set = _encode_content_token_set(tokenizer, ev_caps)
        ref_tok_set = _encode_content_token_set(tokenizer, refs)
        for tr in res_std["token_traces"]:
            tid = int(tr["token_id"])
            if tid in ret_tok_set:
                if tid in ref_tok_set:
                    pos_vbfs.append(float(tr["vbf"]))
                else:
                    neg_vbfs.append(float(tr["vbf"]))

        # VBF-Decode on the exact same retrieved captions
        if ledger is not None:
            ledger.reserve_beam5_decode()
        t1 = time.perf_counter()
        res_vbf = vbf_beam_search_decode(
            llama_model,
            tokenizer,
            prompt_embeds_vs=p_vs,
            prompt_embeds_v0=p_v0,
            prompt_embeds_m0=p_m0,
            cfg=cfg_vbf,
            record_token_traces=False,
        )
        if ledger is not None:
            ledger.record_beam5_completion(time.perf_counter() - t1, peak_vram_gib=_cur_cuda_vram_gib())
        preds_vbf[vid] = res_vbf["caption"]

    auroc_res = compute_vbf_token_discrimination_auroc(pos_vbfs, neg_vbfs, pass_threshold=auroc_threshold)
    sc_std = scorer_fn(preds_std, refs_map)
    sc_vbf = scorer_fn(preds_vbf, refs_map)
    a_arr = np.asarray([float(sc_vbf[v]) for v in vids], dtype=np.float64)
    b_arr = np.asarray([float(sc_std[v]) for v in vids], dtype=np.float64)
    boot = source_clustered_paired_bootstrap(a_arr, b_arr, source_ids, n_boot=int(n_boot), seed=20261219)

    lex_std = _lex_audit(preds_std, refs_map, vids)
    lex_vbf = _lex_audit(preds_vbf, refs_map, vids)

    if ledger is not None:
        snap = ledger.snapshot(output_dir_for_disk_audit=out_dir)
        assert int(snap["counts"]["physical_llm_backward_steps"]) == 0
        assert int(snap["counts"]["physical_retriever_backward_steps"]) == 0
    else:
        snap = None

    report = {
        "schema_version": "uarcap_vbf_scale_gate_vbf0_v1",
        "generated_utc": utc_now_iso(),
        "n_probe_videos": len(vids),
        "n_unique_sources": len(set(source_ids)),
        "vbf_token_auroc": auroc_res,
        "cider_std_mean": round(float(b_arr.mean()), 6),
        "cider_vbf_mean": round(float(a_arr.mean()), 6),
        "paired_cider_delta_vbf_minus_std": boot,
        "lexical_audit_std": lex_std,
        "lexical_audit_vbf": lex_vbf,
        "vbf_config": cfg_vbf.to_dict(),
        "ledger_snapshot": snap,
    }
    atomic_write_json(out_dir / "GATE_VBF0_PROBE_REPORT.json", report)
    return report


def _build_training_step_pool(
    *,
    q_global: np.ndarray,
    E_source: np.ndarray,
    small_rows: np.ndarray,
    large_rows: np.ndarray,
    hubness_large: np.ndarray,
    n_small_take: int = 4,
    n_newcomer_take: int = 4,
    n_random_take: int = 2,
    rng: np.random.Generator,
) -> list[int]:
    """Construct expansion-competition training pool combining small incumbents, large newcomers, and calibrated deep candidates."""
    small_set = set(int(x) for x in small_rows.tolist())
    small_top = select_topk_raw(q_global, E_source, small_rows, k=max(n_small_take, 2))
    large_top = select_topk_raw(q_global, E_source, large_rows, k=max(n_small_take + n_newcomer_take * 3, 16))

    pool: list[int] = []
    seen: set[int] = set()
    for r in small_top[:n_small_take]:
        if r not in seen:
            pool.append(r)
            seen.add(r)
    newcomers = [r for r in large_top if r not in small_set and r not in seen]
    for r in newcomers[:n_newcomer_take]:
        pool.append(r)
        seen.add(r)

    # Also include hubness-calibrated deep candidates from large corpus
    cal_top = select_qb_norm_mmr(
        q_global, E_source, large_rows, hubness_large, k=max(n_random_take + 2, 4), pool_m=min(64, len(large_rows))
    )
    for r in cal_top:
        if r not in seen and len(pool) < n_small_take + n_newcomer_take + n_random_take:
            pool.append(r)
            seen.add(r)

    # Backfill if pool is smaller than requested
    rem = [int(x) for x in large_rows.tolist() if int(x) not in seen]
    if rem and len(pool) < n_small_take + n_newcomer_take + n_random_take:
        take = min(len(rem), (n_small_take + n_newcomer_take + n_random_take) - len(pool))
        for idx in rng.choice(len(rem), size=take, replace=False):
            r = rem[int(idx)]
            pool.append(r)
            seen.add(r)
    return pool


def run_vbf_scale_factorial_shootout(
    *,
    llama_model: torch.nn.Module,
    tokenizer: Any,
    prompt_builder: EVCapPromptBuilder,
    uvbf_scorer: UVBFUtilityScorer,
    scorer_fn: Callable[[Mapping[str, str], Mapping[str, Sequence[str]]], Mapping[str, float]],
    E_source: np.ndarray,  # [N_total, D]
    corpus_captions: Sequence[str],
    small_active_rows: np.ndarray,
    large_active_rows: np.ndarray,
    train_videos: Sequence[Mapping[str, Any]],
    dev_videos: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    sr_cfg: SRNetConfig | None = None,
    vbf_cfg: VBFDecodeConfig | None = None,
    ledger: PersistentGPUBudgetLedger | None = None,
    k_eval: int = 5,
    pool_m_eval: int = 64,
    n_epochs: int = 4,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    max_teacher_steps_per_video: int = 2,
    n_pool_train: int = 8,
    n_boot: int = 10000,
    seed: int = 20261219,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """End-to-end crash-resumable 2x2 factorial (`SR-Net` x `VBF-Decode`) + `qb_norm_mmr` DiD shootout."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_vids = [str(v["video_id"]) for v in train_videos]
    dev_vids = [str(v["video_id"]) for v in dev_videos]
    assert_not_sealed_video_ids(train_vids, context="vbf_scale_train")
    assert_not_sealed_video_ids(dev_vids, context="vbf_scale_dev")

    train_srcs = {str(v.get("source_id", v["video_id"])) for v in train_videos}
    dev_srcs = {str(v.get("source_id", v["video_id"])) for v in dev_videos}
    overlap = sorted(train_srcs & dev_srcs)
    if overlap:
        raise RuntimeError(f"SOURCE_LEAKAGE_DETECTED: {len(overlap)} sources overlap train & dev (first 5: {overlap[:5]})")

    small_arr = np.asarray(small_active_rows, dtype=np.int64)
    large_arr = np.asarray(large_active_rows, dtype=np.int64)
    if not set(small_arr.tolist()).issubset(set(large_arr.tolist())):
        raise RuntimeError("NESTED_CORPUS_VIOLATION: small_active_rows MUST be a strict subset of large_active_rows.")

    dev_t = torch.device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))

    # 1. Compute in-distribution mean visual prefix embedding strictly from TRAIN videos!
    mean_vis = torch.stack([v["visual_embeds"].detach().float().cpu() for v in train_videos], dim=0).mean(dim=0)
    mean_vis_dev = mean_vis.to(device=dev_t, dtype=train_videos[0]["visual_embeds"].dtype)
    p_m0 = prompt_builder.build(mean_vis_dev, []).prompt_embeds

    # 2. Compute corpus geometry stats using strictly TRAIN query bank (zero dev leakage!)
    q_bank = np.stack([np.asarray(v["q_global"], dtype=np.float32) for v in train_videos], axis=0)
    hub_small, dens_small, len_small = compute_corpus_geometry_stats(
        E_source[small_arr], q_bank, [corpus_captions[int(i)] for i in small_arr]
    )
    hub_large, dens_large, len_large = compute_corpus_geometry_stats(
        E_source[large_arr], q_bank, [corpus_captions[int(i)] for i in large_arr]
    )
    large_row_to_loc = {int(r): idx for idx, r in enumerate(large_arr.tolist())}

    # 3. Collect U-VBF sequential marginal utility supervision on TRAIN videos (cached & budgeted!)
    train_supervision: list[dict[str, Any]] = []
    for v in train_videos:
        vid = str(v["video_id"])
        vis = v["visual_embeds"]
        refs = [str(r) for r in v["references"]]
        pool_rows = _build_training_step_pool(
            q_global=np.asarray(v["q_global"], dtype=np.float32),
            E_source=E_source,
            small_rows=small_arr,
            large_rows=large_arr,
            hubness_large=hub_large,
            n_small_take=max(2, n_pool_train // 3),
            n_newcomer_take=max(2, n_pool_train // 3),
            n_random_take=max(2, n_pool_train - 2 * max(2, n_pool_train // 3)),
            rng=rng,
        )
        pool_locs = [large_row_to_loc[r] for r in pool_rows]
        pool_caps = [str(corpus_captions[r]) for r in pool_rows]

        teacher_steps: list[tuple[list[int], torch.Tensor, list[int]]] = []
        prefix_local: list[int] = []
        prefix_caps: list[str] = []
        cur_u_base = 0.0

        for _step in range(min(int(max_teacher_steps_per_video), max(1, len(pool_rows) - 1))):
            cands = [i for i in range(len(pool_rows)) if i not in prefix_local]
            if len(cands) < 2:
                break
            marg_u = torch.zeros((len(pool_rows),), dtype=torch.float32)
            best_c = cands[0]
            best_val = -1e18
            for ci in cands:
                trial_caps = prefix_caps + [pool_caps[ci]]
                was_cached = uvbf_scorer.is_cached(vid, trial_caps, refs)
                if ledger is not None:
                    if was_cached:
                        ledger.record_u_idf_cache_hit()
                    else:
                        ledger.reserve_u_idf_pass()
                t0 = time.perf_counter()
                res_u = uvbf_scorer.score_utility(vid, vis, trial_caps, refs)
                if ledger is not None and not was_cached:
                    ledger.record_u_idf_completion(time.perf_counter() - t0, peak_vram_gib=_cur_cuda_vram_gib())
                u_val = float(res_u["u_vbf"])
                gain = u_val - cur_u_base
                marg_u[ci] = gain
                if u_val > best_val:
                    best_val = u_val
                    best_c = ci
            teacher_steps.append((list(prefix_local), marg_u, list(cands)))
            prefix_local.append(best_c)
            prefix_caps.append(pool_caps[best_c])
            cur_u_base = best_val

        train_supervision.append(
            {
                "video_id": vid,
                "q_global": torch.as_tensor(np.asarray(v["q_global"], dtype=np.float32), device=dev_t),
                "temporal_windows": torch.as_tensor(np.asarray(v["temporal_windows"], dtype=np.float32), device=dev_t),
                "pool_embs": torch.as_tensor(np.asarray(E_source[pool_rows], dtype=np.float32), device=dev_t),
                "pool_hub": torch.as_tensor(hub_large[pool_locs], dtype=torch.float32, device=dev_t),
                "pool_dens": torch.as_tensor(dens_large[pool_locs], dtype=torch.float32, device=dev_t),
                "pool_len": torch.as_tensor(len_large[pool_locs], dtype=torch.float32, device=dev_t),
                "teacher_steps": teacher_steps,
            }
        )

    # 4. Train SR-Net with strict separated retriever backward accounting & crash-resumable epoch checkpoints!
    model_sr = ScaleRobustSubmodularRetriever(sr_cfg or SRNetConfig()).to(dev_t)
    optimizer = torch.optim.AdamW(
        [p for p in model_sr.parameters() if p.requires_grad],
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    inprog_ckpt = ckpt_dir / "sr_net_inprogress.pt"
    final_ckpt = ckpt_dir / "sr_net_final.pt"
    start_epoch = 0
    loss_history: list[float] = []
    resumed_from_epoch = 0

    if final_ckpt.exists():
        st_f = safe_torch_load(final_ckpt, map_location=str(dev_t))
        model_sr.load_state_dict(st_f["model_state_dict"])
        loss_history = list(st_f.get("loss_history", []))
        start_epoch = int(n_epochs)
        resumed_from_epoch = int(n_epochs)
    elif inprog_ckpt.exists():
        st_p = safe_torch_load(inprog_ckpt, map_location=str(dev_t))
        model_sr.load_state_dict(st_p["model_state_dict"])
        optimizer.load_state_dict(st_p["optimizer_state_dict"])
        if "torch_rng_state" in st_p:
            torch.set_rng_state(st_p["torch_rng_state"])
        if "numpy_rng_state" in st_p:
            np.random.set_state(st_p["numpy_rng_state"])
        loss_history = list(st_p.get("loss_history", []))
        start_epoch = int(st_p["epoch_completed"])
        resumed_from_epoch = start_epoch

    model_sr.train()
    for ep in range(start_epoch, int(n_epochs)):
        order = np.random.permutation(len(train_supervision))
        ep_losses: list[float] = []
        for idx in order.tolist():
            rec = train_supervision[idx]
            if not rec["teacher_steps"]:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = model_sr.listwise_distillation_loss(
                q_global=rec["q_global"],
                temporal_windows=rec["temporal_windows"],
                pool_embs=rec["pool_embs"],
                pool_hubness_z=rec["pool_hub"],
                pool_density_z=rec["pool_dens"],
                pool_excess_len=rec["pool_len"],
                teacher_steps=rec["teacher_steps"],
            )
            if ledger is not None:
                ledger.reserve_retriever_backward_step(
                    arm_name="sr_net_u_vbf",
                    current_vram_gib=_cur_cuda_vram_gib(),
                )
            t_b0 = time.perf_counter()
            try:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_sr.parameters(), max_norm=2.0)
                optimizer.step()
            except Exception as exc:
                if ledger is not None:
                    ledger.record_retriever_backward_failure(
                        f"{type(exc).__name__}: {exc}",
                        arm_name="sr_net_u_vbf",
                        peak_vram_gib=_cur_cuda_vram_gib(),
                    )
                raise
            if ledger is not None:
                ledger.record_retriever_backward_completion(
                    time.perf_counter() - t_b0,
                    peak_vram_gib=_cur_cuda_vram_gib(),
                )
            ep_losses.append(float(loss.detach().item()))

        mean_ep_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        loss_history.append(round(mean_ep_loss, 6))
        if ledger is not None:
            ledger.save(output_dir_for_disk_audit=out_dir)

        tmp_p = inprog_ckpt.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch_completed": ep + 1,
                "model_state_dict": model_sr.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "numpy_rng_state": np.random.get_state(),
                "loss_history": loss_history,
            },
            tmp_p,
        )
        tmp_p.replace(inprog_ckpt)

    if not final_ckpt.exists():
        tmp_f = final_ckpt.with_suffix(".pt.tmp")
        torch.save(
            {
                "model_state_dict": model_sr.state_dict(),
                "loss_history": loss_history,
                "sr_summary": model_sr.export_summary(),
            },
            tmp_f,
        )
        tmp_f.replace(final_ckpt)

    model_sr.eval()

    # 5. Evaluate 2x2 Factorial + Strong Zero-Param Comparator across BOTH small & large corpora!
    cfg_vbf = vbf_cfg or VBFDecodeConfig()
    cfg_std = VBFDecodeConfig(**{**cfg_vbf.to_dict(), "disabled_passthrough": True})

    arm_specs = [
        ("orig_std", "orig", cfg_std),
        ("orig_vbf_decode", "orig", cfg_vbf),
        ("qb_norm_mmr_std", "qb_norm_mmr", cfg_std),
        ("sr_net_std", "sr_net", cfg_std),
        ("sr_net_vbf_scale", "sr_net", cfg_vbf),
    ]
    scale_specs = [
        ("small", small_arr, hub_small, dens_small, len_small),
        ("large", large_arr, hub_large, dens_large, len_large),
    ]

    refs_dev = {str(v["video_id"]): [str(r) for r in v["references"]] for v in dev_videos}
    dev_source_ids = [str(v.get("source_id", v["video_id"])) for v in dev_videos]

    # Cache exact retrieved rows per (scale, retriever_kind, vid) and decodes per (scale, ret_kind, dec_mode, vid)
    ret_cache: dict[tuple[str, str, str], list[int]] = {}
    scores_by_scale_arm: dict[str, dict[str, np.ndarray]] = {"small": {}, "large": {}}
    arm_summaries: dict[str, dict[str, Any]] = {"small": {}, "large": {}}

    for scale_name, act_rows, h_z, d_z, ex_l in scale_specs:
        for arm_name, ret_kind, dec_cfg in arm_specs:
            preds: dict[str, str] = {}
            for v in dev_videos:
                vid = str(v["video_id"])
                rkey = (scale_name, ret_kind, vid)
                if rkey not in ret_cache:
                    q_np = np.asarray(v["q_global"], dtype=np.float32)
                    if ret_kind == "orig":
                        rows = select_topk_raw(q_np, E_source, act_rows, k=int(k_eval))
                    elif ret_kind == "qb_norm_mmr":
                        rows = select_qb_norm_mmr(
                            q_np, E_source, act_rows, h_z, k=int(k_eval), pool_m=int(pool_m_eval)
                        )
                    elif ret_kind == "sr_net":
                        rows = model_sr.retrieve_chunked_corpus(
                            q_global=torch.as_tensor(q_np, device=dev_t),
                            temporal_windows=torch.as_tensor(np.asarray(v["temporal_windows"], dtype=np.float32), device=dev_t),
                            E_source=E_source,
                            active_row_indices=act_rows,
                            hubness_z_active=h_z,
                            density_z_active=d_z,
                            excess_len_active=ex_l,
                            k=int(k_eval),
                            pool_m=int(pool_m_eval),
                        )
                    else:
                        raise ValueError(f"Unknown ret_kind: {ret_kind}")
                    ret_cache[rkey] = rows

                ev_caps = [str(corpus_captions[r]) for r in ret_cache[rkey]]
                vis = v["visual_embeds"]
                p_vs = prompt_builder.build(vis, ev_caps).prompt_embeds
                p_v0 = prompt_builder.build(vis, []).prompt_embeds

                if ledger is not None:
                    ledger.reserve_beam5_decode()
                t0 = time.perf_counter()
                dec = vbf_beam_search_decode(
                    llama_model,
                    tokenizer,
                    prompt_embeds_vs=p_vs,
                    prompt_embeds_v0=p_v0,
                    prompt_embeds_m0=p_m0,
                    cfg=dec_cfg,
                )
                if ledger is not None:
                    ledger.record_beam5_completion(time.perf_counter() - t0, peak_vram_gib=_cur_cuda_vram_gib())
                preds[vid] = dec["caption"]

            sc_map = scorer_fn(preds, refs_dev)
            sc_arr = np.asarray([float(sc_map[vid]) for vid in dev_vids], dtype=np.float64)
            scores_by_scale_arm[scale_name][arm_name] = sc_arr
            arm_summaries[scale_name][arm_name] = {
                "mean_cider": round(float(sc_arr.mean()), 6),
                "lexical_audit": _lex_audit(preds, refs_dev, dev_vids),
            }

    # 6. Paired source-clustered bootstrap across all pre-registered factorial contrasts + Scaling DiD!
    comparisons = {
        "large_vbf_decode_main_effect": source_clustered_paired_bootstrap(
            scores_by_scale_arm["large"]["orig_vbf_decode"],
            scores_by_scale_arm["large"]["orig_std"],
            dev_source_ids,
            n_boot=int(n_boot),
            seed=int(seed) + 1,
        ),
        "large_sr_net_main_effect": source_clustered_paired_bootstrap(
            scores_by_scale_arm["large"]["sr_net_std"],
            scores_by_scale_arm["large"]["orig_std"],
            dev_source_ids,
            n_boot=int(n_boot),
            seed=int(seed) + 2,
        ),
        "large_vbf_scale_vs_orig": source_clustered_paired_bootstrap(
            scores_by_scale_arm["large"]["sr_net_vbf_scale"],
            scores_by_scale_arm["large"]["orig_std"],
            dev_source_ids,
            n_boot=int(n_boot),
            seed=int(seed) + 3,
        ),
        "large_vbf_scale_vs_qb_norm_mmr": source_clustered_paired_bootstrap(
            scores_by_scale_arm["large"]["sr_net_vbf_scale"],
            scores_by_scale_arm["large"]["qb_norm_mmr_std"],
            dev_source_ids,
            n_boot=int(n_boot),
            seed=int(seed) + 4,
        ),
        "small_vbf_scale_vs_orig_no_regression": source_clustered_paired_bootstrap(
            scores_by_scale_arm["small"]["sr_net_vbf_scale"],
            scores_by_scale_arm["small"]["orig_std"],
            dev_source_ids,
            n_boot=int(n_boot),
            seed=int(seed) + 5,
        ),
        "corpus_scaling_did_vbf_scale_vs_orig": source_clustered_paired_bootstrap(
            scores_by_scale_arm["large"]["sr_net_vbf_scale"] - scores_by_scale_arm["small"]["sr_net_vbf_scale"],
            scores_by_scale_arm["large"]["orig_std"] - scores_by_scale_arm["small"]["orig_std"],
            dev_source_ids,
            n_boot=int(n_boot),
            seed=int(seed) + 6,
        ),
    }

    if ledger is not None:
        ledger_snap = ledger.snapshot(output_dir_for_disk_audit=out_dir)
        assert int(ledger_snap["counts"]["physical_llm_backward_steps"]) == 0, (
            "INVARIANT_VIOLATION: Frozen LLM backward steps MUST remain 0!"
        )
    else:
        ledger_snap = None

    report = {
        "schema_version": "uarcap_vbf_scale_factorial_v1",
        "generated_utc": utc_now_iso(),
        "n_train_videos": len(train_vids),
        "n_dev_videos": len(dev_vids),
        "n_small_corpus": int(len(small_arr)),
        "n_large_corpus": int(len(large_arr)),
        "k_eval": int(k_eval),
        "n_epochs": int(n_epochs),
        "resumed_from_epoch": int(resumed_from_epoch),
        "loss_history": loss_history,
        "sr_net_summary": model_sr.export_summary(),
        "vbf_decode_config": cfg_vbf.to_dict(),
        "arm_summaries": arm_summaries,
        "paired_comparisons": comparisons,
        "ledger_snapshot": ledger_snap,
    }
    atomic_write_json(out_dir / "VBF_SCALE_FACTORIAL_REPORT.json", report)
    return report
