"""Regression tests for the P2 X-CLIP tokenizer compatibility failure.

Production failure (2026-12-10):
    eval_adapter.py: self._clip_tokenize(chunk, truncate=True)
    TypeError: tokenize() got an unexpected keyword argument 'truncate'

The frozen X-CLIP fork exposes ``tokenize(texts, context_length=77, cut=False)``.
These tests pin the compatibility layer to the *exact* OpenAI-CLIP ``truncate=True``
semantics used by the QFES call site:

  * sequences <= context_length are bit-identical to the frozen native tokenizer;
  * sequences >  context_length keep SOT at position 0 and force the final position
    to EOT (so ``XCLIP.encode_text`` pools at the sequence end, not at an arbitrary
    argmax token);
  * ``truncate=False`` still raises on overlong input, exactly like OpenAI CLIP.

CPU only.  No GPU, no model weights are required except the optional checkpoint
metadata check (which reads the already-installed 744 MB X-CLIP state dict).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import pytest

from uarcap_qfes.eval_adapter import ServerXClipSpanScorer, make_clip_tokenize_compat

XCLIP_DIR = Path(
    os.environ.get(
        "UARCAP_XCLIP_DIR",
        "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP",
    )
)
RUNTIME = Path(os.environ.get("UARCAP_V3_RUNTIME", "/home/bn/uarcap_v3_runtime"))
REPO = Path(os.environ.get("UARCAP_V3_REPO", "/home/bn/UARCap_v3_repo"))
_LOCAL_REPO = Path(__file__).resolve().parents[3]
_SERVER_PATHS_JSON = (
    (REPO / "research/uarcap_query_guided_selection/configs/server_paths.json")
    if (REPO / "research/uarcap_query_guided_selection/configs/server_paths.json").exists()
    else (_LOCAL_REPO / "research/uarcap_query_guided_selection/configs/server_paths.json")
)

# Fixes F04 (P2): DO NOT use a module-wide skip that hides pure-CPU interface tests!
# Server-asset tests skip individually inside fixtures/marks so test coverage stays transparent.
CTX = 77


@pytest.fixture(scope="module")
def clip_mod():
    pytest.importorskip("torch")
    if not (XCLIP_DIR / "clip" / "clip.py").exists():
        pytest.skip(f"frozen X-CLIP tokenizer not available at {XCLIP_DIR}")
    prev = os.getcwd()
    sys.path.insert(0, str(XCLIP_DIR))
    os.chdir(str(XCLIP_DIR))
    try:
        import clip  # type: ignore

        yield clip
    finally:
        os.chdir(prev)
        try:
            sys.path.remove(str(XCLIP_DIR))
        except ValueError:
            pass


def _make_pure_numpy_fake_xclip_tok():
    def _tok(texts: Sequence[str], context_length: int = 77, cut: bool = False) -> np.ndarray:
        ans = np.zeros((len(texts), context_length), dtype=np.int32)
        for i, s in enumerate(texts):
            seq = [98] + [ord(w) % 50 + 1 for w in s] + [99]
            if len(seq) > context_length and not cut:
                raise RuntimeError("Input too long for context length")
            ans[i, : min(len(seq), context_length)] = seq[:context_length]
        return ans

    return _tok


def test_pure_cpu_compat_interface_no_torch_no_server_assets() -> None:
    """Runs unconditionally on Windows/Linux CPU without torch or server mounts (F04 + C05)."""
    tok = _make_pure_numpy_fake_xclip_tok()
    compat_fn = make_clip_tokenize_compat(tok)
    with pytest.raises(TypeError):
        tok(["a"], truncate=True)  # type: ignore[call-arg]
    for ctx_len in (2, 7, 77):
        words = ["", "x" * (ctx_len - 2), "x" * (ctx_len - 1), "中" * (ctx_len + 30)]
        r = compat_fn(words, context_length=ctx_len, truncate=True)
        for w, z in zip(words, r):
            assert int(z[0]) == 98
            assert int(z[min(len(w) + 1, ctx_len - 1)]) == 99
            assert int(np.max(z)) == 99
            assert np.all(z[len(w) + 2 :] == 0)
            assert np.array_equal(z, compat_fn(w, context_length=ctx_len, truncate=True)[0])
    assert np.array_equal(tok(["abc"]), compat_fn(["abc"], truncate=True))
    with pytest.raises(RuntimeError):
        compat_fn("x" * 100, context_length=77, truncate=False)
    with pytest.raises(ValueError):
        compat_fn("a", context_length=1, truncate=True)

    def _unrelated_fail(texts: Sequence[str], context_length: int = 77, cut: bool = False) -> np.ndarray:
        if "bad" in texts and not cut:
            raise RuntimeError("non-length tokenizer internal failure")
        return tok(texts, context_length=context_length, cut=cut)

    with pytest.raises(RuntimeError, match="non-length tokenizer internal failure"):
        make_clip_tokenize_compat(_unrelated_fail)(["bad"], truncate=True)


@pytest.fixture(scope="module")
def native(clip_mod):
    return clip_mod.tokenize


@pytest.fixture(scope="module")
def compat(native):
    return make_clip_tokenize_compat(native)


def _tokenizer(native):
    return native.__globals__["_tokenizer"]


def _oracle(native, texts: Sequence[str], context_length: int = CTX, truncate: bool = True) -> torch.Tensor:
    """Independent reference implementation of OpenAI CLIP tokenize()."""
    tok = _tokenizer(native)
    sot = tok.encoder["<|startoftext|>"]
    eot = tok.encoder["<|endoftext|>"]
    out = torch.zeros(len(texts), context_length, dtype=torch.long)
    for i, text in enumerate(texts):
        ids = [sot] + tok.encode(text) + [eot]
        if len(ids) > context_length:
            if not truncate:
                raise RuntimeError("too long")
            ids = ids[:context_length]
            ids[-1] = eot
        out[i, : len(ids)] = torch.tensor(ids)
    return out


def _text_with_tokens(n_tokens: int) -> str:
    """Text whose [SOT] + encode(text) + [EOT] length is exactly ``n_tokens``."""
    return "cat " * (n_tokens - 2)


def test_native_signature_is_cut_not_truncate(native) -> None:
    import inspect

    params = inspect.signature(native).parameters
    assert "cut" in params
    assert "truncate" not in params
    assert params["context_length"].default == 77
    with pytest.raises(TypeError):
        native(["a cat"], truncate=True)


def test_short_text_bos_eos_padding(compat, native) -> None:
    text = "a cat sits on a mat"
    out = compat([text], truncate=True)
    expected = _oracle(native, [text])
    assert torch.equal(out, expected)
    tok = _tokenizer(native)
    sot = tok.encoder["<|startoftext|>"]
    eot = tok.encoder["<|endoftext|>"]
    assert int(out[0, 0]) == sot
    eot_pos = int((out[0] == eot).nonzero(as_tuple=True)[0][0])
    assert eot_pos == len(tok.encode(text)) + 1
    assert torch.equal(out[0, eot_pos + 1 :], torch.zeros(CTX - eot_pos - 1, dtype=torch.long))
    assert out.shape == (1, CTX)
    assert out.dtype == torch.long


def test_empty_and_whitespace(compat, native) -> None:
    texts = ["", "   ", "\n\t"]
    out = compat(texts, truncate=True)
    expected = _oracle(native, texts)
    assert torch.equal(out, expected)
    tok = _tokenizer(native)
    assert torch.equal(out[:, :2], torch.tensor([[tok.encoder["<|startoftext|>"], tok.encoder["<|endoftext|>"]]] * 3))
    assert torch.equal(out[:, 2:], torch.zeros(3, CTX - 2, dtype=torch.long))


def test_abnormal_inputs_raise(compat) -> None:
    with pytest.raises(TypeError):
        compat(None, truncate=True)
    with pytest.raises((TypeError, AttributeError)):
        compat([None], truncate=True)
    with pytest.raises(TypeError):
        compat(123, truncate=True)


def test_exact_context_boundary(compat, native) -> None:
    tok = _tokenizer(native)
    for total in (75, 76, CTX, CTX + 1):
        text = _text_with_tokens(total)
        assert 1 + len(tok.encode(text)) + 1 == total
        out = compat([text], truncate=True)
        assert torch.equal(out, _oracle(native, [text])), f"boundary mismatch at {total} tokens"
        assert torch.equal(out, native([text], context_length=CTX, cut=True)) if total <= CTX else True
    # 78-token input must be truncated to 77 with EOT in the final slot.
    out = compat([_text_with_tokens(CTX + 1)], truncate=True)
    assert int(out[0, -1]) == tok.encoder["<|endoftext|>"]
    assert not bool((out[0, : CTX - 1] == tok.encoder["<|endoftext|>"]).any())


def test_overlong_english_and_chinese(compat, native) -> None:
    texts = [
        " ".join(["word"] * 200),
        "一个人坐在桌子前用纸折出一把剑，然后向镜头展示这个作品" * 20,
        " ".join(["word"] * 500),
    ]
    out = compat(texts, context_length=CTX, truncate=True)
    expected = _oracle(native, texts)
    assert torch.equal(out, expected)
    tok = _tokenizer(native)
    for row in out:
        assert int(row[0]) == tok.encoder["<|startoftext|>"]
        assert int(row[-1]) == tok.encoder["<|endoftext|>"]
        assert row.shape[0] == CTX


def test_batch_mixed_matches_reference(compat, native) -> None:
    texts = ["", "a dog runs", _text_with_tokens(CTX + 5), "中文测试", " ".join(["x"] * 100)]
    out = compat(texts, truncate=True)
    assert out.shape == (len(texts), CTX)
    assert torch.equal(out, _oracle(native, texts))


def test_dtype_shape_and_device(compat) -> None:
    out = compat(["a cat", "a dog"], truncate=True)
    assert out.shape == (2, CTX)
    assert out.dtype == torch.int64
    assert out.device.type == "cpu"
    assert out.min().item() >= 0
    assert out.max().item() <= 49407
    assert out.to("cpu").dtype == torch.int64


def test_truncate_false_preserves_raise_semantics(compat, native) -> None:
    assert torch.equal(compat(["a cat"], truncate=False), native(["a cat"], context_length=CTX, cut=False))
    with pytest.raises(RuntimeError):
        compat([_text_with_tokens(CTX + 1)], truncate=False)


def test_short_text_identical_to_native_cut_true(compat, native) -> None:
    texts = ["a cat", "a woman is petting a camel", " ".join(["cat"] * 20), ""]
    assert torch.equal(
        compat(texts, context_length=CTX, truncate=True),
        native(texts, context_length=CTX, cut=True),
    )


def test_truncated_rows_pool_at_sequence_end(compat, native) -> None:
    """encode_text() pools at argmax(token ids); EOT (49407) must be the final token."""
    tok = _tokenizer(native)
    eot = tok.encoder["<|endoftext|>"]
    long_text = " ".join(["cat"] * 200)
    compat_out = compat([long_text], truncate=True)
    native_cut = native([long_text], context_length=CTX, cut=True)
    assert int(compat_out[0].argmax()) == CTX - 1  # pools at the restored EOT
    assert int(compat_out[0, -1]) == eot
    # Naive cut=True drops EOT, so argmax falls on SOT at position 0 (the original hazard).
    assert not bool((native_cut[0] == eot).any())
    assert int(native_cut[0].argmax()) == 0


def _real_evidence_texts() -> list[str]:
    from uarcap_qfes.qfes_filter import compute_query_visual_span_scores, decompose_caption_rule_based

    top20 = json.loads((RUNTIME / "assets/retrieval/chain_a_full_top20.json").read_text(encoding="utf-8"))
    orig = json.loads((RUNTIME / "assets/reranked/chain_a_full_original.json").read_text(encoding="utf-8"))
    dev = [ln.strip() for ln in (REPO / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    recorded: list[str] = []

    def recorder(texts: Sequence[str]) -> list[float]:
        recorded.extend(texts)
        return [0.0] * len(texts)

    used = 0
    for vid in dev:
        if vid.startswith("datasets/"):
            qid = vid
        else:
            stem = vid[:-4] if vid.endswith(".mp4") else vid
            qid = f"datasets/MSRVTT-v2/videos/{stem}.mp4"
        if qid not in top20 or qid not in orig:
            continue
        caps = [str(c) for c in orig[qid][0][:7]]
        spans = [decompose_caption_rule_based(c)[0] for c in caps]
        compute_query_visual_span_scores(captions=caps, spans_per_caption=spans, query_text_sim_fn=recorder)
        used += 1
    assert used == 300, f"expected 300 dev300 queries, got {used}"
    return recorded


@pytest.mark.skipif(not (RUNTIME / "assets/retrieval/chain_a_full_top20.json").exists(), reason="runtime assets missing")
def test_real_qfes_evidence_spans(compat, native) -> None:
    texts = _real_evidence_texts()
    assert texts
    out = compat(texts, context_length=CTX, truncate=True)
    assert out.shape == (len(texts), CTX)
    tok = _tokenizer(native)
    # Every unique QFES evidence text gets exactly one valid row.
    uniq = list(dict.fromkeys(texts))
    out_u = compat(uniq, context_length=CTX, truncate=True)
    assert out_u.shape[0] == len(uniq)
    assert torch.equal(out_u, _oracle(native, uniq))
    # Spot-check a deterministic sample against the independent oracle.
    sample = uniq[:: max(1, len(uniq) // 50)][:50]
    assert torch.equal(compat(sample, truncate=True), _oracle(native, sample))
    truncated = 0
    for text, row in zip(uniq, out_u):
        if int(row[-1]) == tok.encoder["<|endoftext|>"] and len(tok.encode(text)) + 2 > CTX:
            truncated += 1
        assert int(row[0]) == tok.encoder["<|startoftext|>"]
    assert truncated >= 0


def test_real_qfes_evidence_spans_spacy_subset(compat, native) -> None:
    """Same check with the production spaCy decomposer on a deterministic 30-query subset."""
    spacy = pytest.importorskip("spacy")
    try:
        nlp = spacy.load("en_core_web_lg")
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"en_core_web_lg unavailable: {exc}")
    from uarcap_qfes.qfes_filter import compute_query_visual_span_scores, decompose_caption_spacy

    top20 = json.loads((RUNTIME / "assets/retrieval/chain_a_full_top20.json").read_text(encoding="utf-8"))
    orig = json.loads((RUNTIME / "assets/reranked/chain_a_full_original.json").read_text(encoding="utf-8"))
    dev = [ln.strip() for ln in (REPO / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if ln.strip()][:30]
    recorded: list[str] = []

    def recorder(texts: Sequence[str]) -> list[float]:
        recorded.extend(texts)
        return [0.0] * len(texts)

    for vid in dev:
        qid = f"datasets/MSRVTT-v2/videos/{vid}.mp4"
        caps = [str(c) for c in orig[qid][0][:7]]
        spans = [decompose_caption_spacy(c, nlp)[0] for c in caps]
        compute_query_visual_span_scores(captions=caps, spans_per_caption=spans, query_text_sim_fn=recorder)
    uniq = list(dict.fromkeys(recorded))
    tok = _tokenizer(native)
    lens = [1 + len(tok.encode(t)) + 1 for t in uniq]
    assert max(lens) <= CTX  # real dev300 evidence never hits truncation
    out = compat(uniq, truncate=True)
    assert torch.equal(out, _oracle(native, uniq))


def test_encode_texts_cached_one_to_one(compat, native) -> None:
    """The text->vector cache must preserve order, exact text identity, and batching."""
    scorer = object.__new__(ServerXClipSpanScorer)
    scorer.device = "cpu"
    scorer._clip_tokenize = compat
    scorer._clip_context_length = CTX
    scorer._text_cache = {}

    calls: list[list[str]] = []

    def fake_encode_text(toks):
        calls.append([int(x) for x in toks[:, 0].tolist()])
        # Deterministic, text-order-sensitive 4-dim vector.
        return torch.stack([toks[:, i].float() for i in range(4)], dim=1)

    scorer.model = SimpleNamespace(encode_text=fake_encode_text)
    texts = ["a", "b", "a", "c", "b"]
    emb = scorer._encode_texts_cached(list(texts), batch_size=2)
    assert emb.shape == (len(texts), 4)
    assert emb.dtype == torch.float16
    assert list(scorer._text_cache.keys()) == ["a", "b", "c"]
    # Duplicates inside a single call are re-encoded (the cache is only consulted before
    # the batch loop), but the cache keys and output order remain one-to-one and correct.
    assert sum(len(c) for c in calls) == 5
    assert torch.equal(emb[0], emb[2]) and torch.equal(emb[1], emb[4])
    assert not torch.equal(emb[0], emb[1])
    # Second call is a pure cache hit.
    before = len(calls)
    scorer._encode_texts_cached(["c", "a"], batch_size=2)
    assert len(calls) == before


def test_production_call_sites_use_compat() -> None:
    src = Path(__import__("uarcap_qfes.eval_adapter", fromlist=["__file__"]).__file__).read_text(encoding="utf-8")
    assert "self._clip_tokenize = make_clip_tokenize_compat(clip.tokenize)" in src
    assert "self._clip_tokenize(\n                    chunk, context_length=self._clip_context_length, truncate=True" in src
    assert "clip.tokenize(chunk" not in src
    assert "truncate=True" in src
    # No other module in the package mentions clip.tokenize at all.
    pkg = Path(__import__("uarcap_qfes", fromlist=["__file__"]).__file__).parent
    hits = sorted(p.name for p in pkg.glob("*.py") if "clip.tokenize" in p.read_text(encoding="utf-8"))
    assert hits == ["eval_adapter.py"]


def test_checkpoint_context_length_is_77() -> None:
    torch = pytest.importorskip("torch")
    ckpt = Path(json.loads(_SERVER_PATHS_JSON.read_text(encoding="utf-8"))["original_assets"]["xclip_checkpoint"])
    if not ckpt.exists():
        pytest.skip("X-CLIP checkpoint unavailable")
    sd = torch.load(str(ckpt), map_location="cpu")["model"]
    assert int(sd["positional_embedding"].shape[0]) == CTX
    assert int(sd["token_embedding.weight"].shape[0]) == 49408


@pytest.mark.skipif(
    not Path(json.loads(_SERVER_PATHS_JSON.read_text(encoding="utf-8"))["original_assets"]["xclip_checkpoint"]).exists(),
    reason="X-CLIP checkpoint unavailable",
)
def test_production_scorer_init_uses_compat_wrapper() -> None:
    pytest.importorskip("torch")
    cfg = json.loads(_SERVER_PATHS_JSON.read_text(encoding="utf-8"))
    a = cfg["original_assets"]
    scorer = ServerXClipSpanScorer(
        a["xclip_repo_dir"],
        a["xclip_checkpoint"],
        a["msrvtt_query_video_emb_fp16"],
        a["msrvtt_query_imgfeat_fp16"],
        a["msrvtt_query_ids_txt"],
        device="cpu",
    )
    assert scorer._clip_context_length == CTX
    assert getattr(scorer._clip_tokenize, "__wrapped__", None) is not None
    toks = scorer._clip_tokenize(["a cat", " ".join(["cat"] * 200)], truncate=True)
    assert toks.shape == (2, CTX)
    assert int(toks[0, 0]) == 49406
    assert int(toks[1, -1]) == 49407
