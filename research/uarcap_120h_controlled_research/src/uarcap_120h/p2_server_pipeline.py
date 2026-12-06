"""Server-side P2 Fine-Grained Filtering Pipeline (X-CLIP Span Scorer + dev300 Freeze + Formal Ext Builder)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .asset_reuse import load_frozen_splits
from .atomic_io import atomic_write_json, load_json, sha256_file, utc_now_iso
from .constants import CONFIGS_DIR, P2_BUDGETS, P2_DATABASES, P2_METHODS, REPO_ROOT
from .fine_grained_filter import (
    audit_p2_filter_integrity_and_non_leakage,
    decompose_caption_spacy,
    filter_query_topk,
    select_and_freeze_p2_from_dev300,
)


def build_vicuna_token_counter(vicuna_dir: str | Path) -> Callable[[str], int]:
    """Load real Vicuna tokenizer on server for exact token budget matching."""
    from transformers import LlamaTokenizer  # type: ignore

    tok = LlamaTokenizer.from_pretrained(str(vicuna_dir), use_fast=False, local_files_only=True)

    def count_tokens(text: str) -> int:
        if not text or not text.strip():
            return 0
        return len(tok.encode(text.strip(), add_special_tokens=False))

    return count_tokens


class ServerXClipSpanScorer:
    """Prompt-conditioned X-CLIP query-to-span similarity scorer reusing frozen query embeddings."""

    def __init__(
        self,
        xclip_dir: str | Path,
        xclip_ckpt: str | Path,
        qemb_path: str | Path,
        qimg_path: str | Path,
        qids_path: str | Path,
        text_batch_size: int = 256,
    ) -> None:
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.text_batch_size = text_batch_size

        all_ids = [ln.strip() for ln in Path(qids_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.qid_to_idx: dict[str, int] = {}
        for i, q in enumerate(all_ids):
            self.qid_to_idx[q] = i
            self.qid_to_idx[f"datasets/MSRVTT-v2/videos/{q}.mp4"] = i

        q_arr = np.array(np.load(qemb_path), copy=True)
        self.Q = F.normalize(torch.from_numpy(q_arr).cuda().float(), dim=1).half()
        self.QI = torch.from_numpy(np.array(np.load(qimg_path), copy=True)).cuda().half()

        class _NullLogger:
            def info(self, msg: Any) -> None:
                pass

        prev_cwd = os.getcwd()
        sys.path.insert(0, str(xclip_dir))
        os.chdir(str(xclip_dir))
        try:
            import clip  # type: ignore
            from models import xclip_all as xclip  # type: ignore

            self.clip = clip
            sd = torch.load(str(xclip_ckpt), map_location="cpu")["model"]
            self.model = (
                xclip.build_model(
                    sd,
                    T=16,
                    droppath=0.0,
                    use_checkpoint=False,
                    logger=_NullLogger(),
                    prompts_alpha=0.1,
                    prompts_layers=2,
                    use_cache=True,
                    mit_layers=1,
                    text_batch_size=0,
                )
                .cuda()
                .eval()
            )
        finally:
            os.chdir(prev_cwd)

        self._text_emb_cache: dict[str, Any] = {}

    def _encode_texts(self, texts: Sequence[str]) -> Any:
        missing = [t for t in texts if t not in self._text_emb_cache]
        if missing:
            for st in range(0, len(missing), self.text_batch_size):
                batch = missing[st : st + self.text_batch_size]
                toks = self.clip.tokenize(batch, context_length=77, cut=True).cuda()
                with self.torch.no_grad(), self.torch.cuda.amp.autocast():
                    emb = self.model.encode_text(toks).half().cpu()
                for t_str, vec in zip(batch, emb):
                    self._text_emb_cache[t_str] = vec
        return self.torch.stack([self._text_emb_cache[t] for t in texts], dim=0).cuda()

    def score_for_query(self, query_key: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        qi = self.qid_to_idx[query_key]
        qv = self.Q[qi : qi + 1]  # [1, D]
        img = self.QI[qi : qi + 1]  # [1, ...]
        xc = self._encode_texts(texts).unsqueeze(0)  # [1, M, D]
        with self.torch.no_grad(), self.torch.cuda.amp.autocast():
            tf = xc + self.model.prompts_generator(xc, img)
            tf_norm = self.F.normalize(tf.float(), dim=2)
            sc = self.torch.bmm(qv.float().unsqueeze(1), tf_norm.transpose(1, 2)).squeeze(0).squeeze(0)
        return [float(x) for x in sc.cpu().tolist()]


def build_p2_filtered_ext_assets(
    db_name: str,
    k: int,
    original_ranked_ext: Mapping[str, Sequence[Any]],
    query_ids: Sequence[str],
    retention_ratio: float,
    alpha: float,
    random_seed: int,
    decompose_fn: Callable[[str], list[Any]],
    query_sim_factory: Callable[[str], Callable[[Sequence[str]], Sequence[float]]],
    token_count_fn: Callable[[str], int],
    out_dir: str | Path,
    methods: Sequence[str] = P2_METHODS,
    prompt_format_mode: str = "natural_clause",
) -> dict[str, Any]:
    """Generate all F1..F5 filtered EVCap ext_path JSONs, full provenance traces, and integrity receipt."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records_by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
    ext_by_method: dict[str, dict[str, list[Any]]] = {m: {} for m in methods}

    for qkey in query_ids:
        payload = original_ranked_ext[qkey]
        pool_caps = [str(c) for c in payload[0]]
        topk_caps = pool_caps[:k]
        topk_scores = [float(s) for s in payload[1][:k]]
        topk_cids = [list(c) for c in payload[2][:k]] if len(payload) >= 3 else [[] for _ in topk_caps]
        sim_fn = query_sim_factory(qkey)

        for method in methods:
            rec = filter_query_topk(
                query_id=qkey,
                pool_top20_captions=pool_caps,
                original_topk_captions=topk_caps,
                method=method,
                retention_ratio=retention_ratio,
                alpha=alpha,
                random_seed=random_seed,
                decompose_fn=decompose_fn,
                query_text_sim_fn=sim_fn if method in {"f4_visual_span", "f5_joint_span"} else None,
                token_count_fn=token_count_fn,
                prompt_format_mode=prompt_format_mode,
            )
            records_by_method[method].append(rec)
            fcaps = rec["filtered_captions"]
            n_out = len(fcaps)
            ext_by_method[method][qkey] = [fcaps, topk_scores[:n_out], topk_cids[:n_out]]

    audit = audit_p2_filter_integrity_and_non_leakage(records_by_method)
    outputs: dict[str, Any] = {
        "schema": "uarcap_120h.p2_filter_build_receipt.v1",
        "generated_utc": utc_now_iso(),
        "database": db_name,
        "k": k,
        "n_queries": len(query_ids),
        "retention_ratio": retention_ratio,
        "alpha": alpha,
        "prompt_format_mode": prompt_format_mode,
        "integrity_and_non_leakage_audit": audit,
        "assets": {},
    }
    if not audit["passed"]:
        atomic_write_json(out / f"p2_{db_name}_k{k}_FAILED_AUDIT.json", outputs)
        raise RuntimeError(f"P2 integrity/non-leakage audit FAILED for {db_name}/k={k}: {audit}")

    for method in methods:
        ext_file = out / f"p2_{db_name}_k{k}_{method}_ext.json"
        trace_file = out / f"p2_{db_name}_k{k}_{method}_traces.json"
        atomic_write_json(ext_file, ext_by_method[method], indent=1, sort_keys=False)
        atomic_write_json(trace_file, records_by_method[method], indent=1, sort_keys=False)
        outputs["assets"][method] = {
            "ext_path": str(ext_file),
            "ext_sha256": sha256_file(ext_file),
            "trace_path": str(trace_file),
        }

    atomic_write_json(out / f"p2_{db_name}_k{k}_build_receipt.json", outputs)
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build server P2 fine-grained filter assets.")
    ap.add_argument("--server-paths", default=str(CONFIGS_DIR / "server_paths.json"))
    ap.add_argument("--p2-config", default=str(CONFIGS_DIR / "p2_filter_frozen_config.json"))
    ap.add_argument("--db", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--original-ext", required=True)
    ap.add_argument("--split", choices=["dev300", "test2990"], required=True)
    ap.add_argument("--retention-ratio", type=float, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    import spacy  # type: ignore

    sp = load_json(args.server_paths)["original_assets"]
    p2_cfg = load_json(args.p2_config)
    splits = load_frozen_splits(REPO_ROOT)
    qids = splits["dev300"] if args.split == "dev300" else splits["test2990"]

    nlp = spacy.load("en_core_web_lg")
    tok_fn = build_vicuna_token_counter(sp["vicuna_tokenizer_dir"])
    scorer = ServerXClipSpanScorer(
        xclip_dir=sp["xclip_repo_dir"],
        xclip_ckpt=sp["xclip_checkpoint"],
        qemb_path=sp["msrvtt_query_video_emb_fp16"],
        qimg_path=sp["msrvtt_query_imgfeat_fp16"],
        qids_path=sp["msrvtt_query_ids_txt"],
    )

    def decompose_fn(cap: str) -> list[Any]:
        return decompose_caption_spacy(cap, nlp=nlp, token_count_fn=tok_fn)

    orig_ext = load_json(args.original_ext)
    t0 = time.time()
    receipt = build_p2_filtered_ext_assets(
        db_name=args.db,
        k=args.k,
        original_ranked_ext=orig_ext,
        query_ids=qids,
        retention_ratio=args.retention_ratio,
        alpha=args.alpha,
        random_seed=int(p2_cfg["random_seeds"]["f2_random_span_seed"]),
        decompose_fn=decompose_fn,
        query_sim_factory=lambda qk: (lambda txts: scorer.score_for_query(qk, txts)),
        token_count_fn=tok_fn,
        out_dir=args.out_dir,
        prompt_format_mode=str(p2_cfg["span_protection"]["prompt_format_mode"]),
    )
    print(json.dumps({"status": "OK", "db": args.db, "k": args.k, "elapsed_sec": round(time.time() - t0, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
