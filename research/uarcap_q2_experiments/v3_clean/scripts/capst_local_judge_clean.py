#!/usr/bin/env python3
"""Fixed locally-reproduced CaReBench CapST judge (v3_clean, fixes BUG-005).

Fixes over legacy `v3/scripts/capst_local_judge.py`:
  1. Raises default `max_new_tokens` from 768 to 2048 (eliminating truncation on 18-26 GT objects).
  2. Explicitly distinguishes 6 component statuses instead of collapsing failures into `1.0`:
       - `OK_SCORED`                (valid extraction & NLI; includes true 0-match -> 0.0)
       - `VALID_EMPTY_EXTRACTION`   (valid JSON `[]`; NEVER assigned precision=1.0! Default policy
                                     is `NA_WITH_COVERAGE_DISCLOSURE` -> `None`, or `ZERO` -> `0.0`)
       - `EXTRACTION_PARSE_FAILURE` (malformed extraction output -> `None`, NEVER converted to `[]`)
       - `NLI_JSON_PARSE_FAILURE`   (malformed NLI JSON or mismatched item count -> `None`)
       - `OUTPUT_TRUNCATED`         (`finish_reason == "length"` or unclosed JSON at token cap -> `None`)
       - `NO_REFERENCE_FACTS`       (0 GT reference items -> `None`, explicitly flagged)
  3. Persists ALL raw judge responses (`raw_judge_calls.jsonl`) AND `pred_events`/`pred_objects`
     on every per-item row for complete post-hoc auditability.
  4. Uses a full deterministic cache key `(judge_model_id, prompt_version, stage, caption_sha256,
     ref_sha256, max_new_tokens)` and bounded retries (`--max-retries 2`).

Note: Per Section 6 policy, legacy CapST is downgraded to exploratory and full CapST is NOT
scheduled by default in the minimal clean server queue. This production script fixes BUG-005
so any future authorized local-judge run is scientifically auditable.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROMPT_VERSION = "capst_official_dream_gpt_v1_strict"
DEFAULT_MODEL = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Jnh_rag/models_campaign/M04_gemma3_27b"
DEFAULT_MODEL_ID = "RedHatAI/gemma-3-27b-it-FP8-dynamic"
GPU_LOCK = "/home/bn/videoufo_research/gpu.lock"
GPU_UUID = "GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d"

SYSTEM = "You are a precise JSON-only evaluator. Follow the requested output format exactly."

EXTRACT_EVENTS_PROMPT = (
    "Below is a description of a video clip:\nVideo Description: {caption}\n\n"
    "Extract at most 10 key events from the above video description paragraph. Requirements:\n"
    "- An event must include an action, motion or movement (NOT STATIC INFORMATION). DON'T repeat same events.\n"
    "- Every event is represented by a brief sentence within 10 words, with a subject, a predicate and optionally an object.\n"
    "- Every event must be atomic.\n"
    "- Scene cuts and camera motions are NOT events.\n"
    "- Substitute pronouns by the nouns they refer to.\n\n"
    'Return ONLY valid JSON: {{"events": ["event1", "event2", ...]}}'
)

EXTRACT_OBJECTS_PROMPT = (
    "Below is a description of a video clip:\nVideo Description: {caption}\n\n"
    "Extract at most 10 key objects from the above video description paragraph. Requirements:\n"
    "- Replace pronouns with nouns based on context.\n"
    "- Describe each atomic object starting with \"There is/are\" within 10 words.\n"
    "- Atmosphere, music, sounds, scene cuts, camera motions, and actions are NOT objects.\n\n"
    'Return ONLY valid JSON: {{"objects": ["There is ...", ...]}}'
)

EVENTS_REL_PROMPT = (
    "Given a video description and a list of events, classify the relationship between the video description "
    "and each event into: entailment, neutral, contradiction.\n\n"
    "Video Description:\n{prediction}\n\nEvents: {events}\n\n"
    'Output ONLY valid JSON: {{"events": [{{"event": "...", "relationship": "entailment|neutral|contradiction", "reason": "..."}}]}}'
)

OBJECTS_REL_PROMPT = (
    "Given a video description and a list of objects, classify the relationship between the video description "
    "and each object into: entailment, neutral, contradiction.\n\n"
    "Video Description:\n{prediction}\n\nObjects: {objects}\n\n"
    'Output ONLY valid JSON: {{"objects": [{{"object": "...", "relationship": "entailment|neutral|contradiction", "reason": "..."}}]}}'
)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def make_cache_key(
    judge_model_id: str,
    stage: str,
    caption_sha: str,
    ref_sha: str,
    max_new_tokens: int,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    blob = f"{judge_model_id}|{prompt_version}|{stage}|{caption_sha}|{ref_sha}|{max_new_tokens}"
    return sha256_text(blob)


def detect_truncation(raw: str, finish_reason: str | None = None, output_tokens: int | None = None, max_new_tokens: int = 2048) -> bool:
    if finish_reason and str(finish_reason).lower() in ("length", "max_tokens", "truncated"):
        return True
    if output_tokens is not None and output_tokens >= max_new_tokens:
        return True
    s = str(raw or "").strip()
    if s and "{" in s and s.count("{") > s.count("}"):
        return True
    return False


def parse_json_strict(raw: str) -> Any:
    s = str(raw or "").strip()
    s = re.sub(r"^<think>.*?</think>\s*", "", s, flags=re.S | re.I).strip()
    s = re.sub(r"^```(?:json|python)?\s*", "", s, flags=re.I).strip()
    s = re.sub(r"\s*```$", "", s).strip()
    cands = [s]
    if "{" in s and "}" in s and s.rfind("}") > s.find("{"):
        cands.append(s[s.find("{") : s.rfind("}") + 1])
    for cand in cands:
        if not cand:
            continue
        try:
            return json.loads(cand)
        except Exception:
            try:
                return ast.literal_eval(cand)
            except Exception:
                pass
    return None


def parse_extracted_list(
    raw: str,
    key: str,
    finish_reason: str | None = None,
    output_tokens: int | None = None,
    max_new_tokens: int = 2048,
) -> dict[str, Any]:
    """Strictly parse extracted events/objects, separating empty list from parse/truncation failures."""
    truncated = detect_truncation(raw, finish_reason=finish_reason, output_tokens=output_tokens, max_new_tokens=max_new_tokens)
    obj = parse_json_strict(raw)
    if truncated and obj is None:
        return {"items": None, "status": "OUTPUT_TRUNCATED", "truncated": True}
    if not isinstance(obj, dict) or key not in obj:
        return {"items": None, "status": "EXTRACTION_PARSE_FAILURE", "truncated": truncated}
    val = obj[key]
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        return {"items": None, "status": "EXTRACTION_PARSE_FAILURE", "truncated": truncated}
    cleaned = [x.strip() for x in val if x.strip()]
    if not cleaned:
        return {"items": [], "status": "VALID_EMPTY_EXTRACTION", "truncated": False}
    return {"items": cleaned, "status": "OK_SCORED", "truncated": False}


def parse_nli_result(
    raw: str,
    key: str,
    expected_len: int,
    finish_reason: str | None = None,
    output_tokens: int | None = None,
    max_new_tokens: int = 2048,
) -> dict[str, Any]:
    """Strictly parse NLI judgments without ever silently defaulting failures to 1.0."""
    if expected_len <= 0:
        return {"score": None, "entailed": 0, "total": 0, "status": "NO_REFERENCE_FACTS", "truncated": False}
    truncated = detect_truncation(raw, finish_reason=finish_reason, output_tokens=output_tokens, max_new_tokens=max_new_tokens)
    obj = parse_json_strict(raw)
    if truncated and obj is None:
        return {"score": None, "entailed": None, "total": expected_len, "status": "OUTPUT_TRUNCATED", "truncated": True}
    if not isinstance(obj, dict) or key not in obj or not isinstance(obj[key], list):
        return {"score": None, "entailed": None, "total": expected_len, "status": "NLI_JSON_PARSE_FAILURE", "truncated": truncated}
    entries = obj[key]
    if len(entries) != expected_len:
        status = "OUTPUT_TRUNCATED" if truncated else "NLI_JSON_PARSE_FAILURE"
        return {"score": None, "entailed": None, "total": expected_len, "status": status, "truncated": truncated}
    hits = 0
    for entry in entries:
        if not isinstance(entry, dict):
            return {"score": None, "entailed": None, "total": expected_len, "status": "NLI_JSON_PARSE_FAILURE", "truncated": truncated}
        rel = str(entry.get("relationship", "")).strip().lower()
        if rel not in ("entailment", "neutral", "contradiction"):
            return {"score": None, "entailed": None, "total": expected_len, "status": "NLI_JSON_PARSE_FAILURE", "truncated": truncated}
        if rel == "entailment":
            hits += 1
    return {
        "score": float(hits / expected_len),
        "entailed": hits,
        "total": expected_len,
        "status": "OK_SCORED" if hits > 0 else "OK_ZERO_MATCH",
        "truncated": False,
    }


def compute_f1(recall: float | None, precision: float | None) -> float | None:
    if recall is None or precision is None:
        return None
    if (recall + precision) == 0.0:
        return 0.0
    return float(2.0 * recall * precision / (recall + precision))


def evaluate_capst_single(
    caption: str,
    reference_caption: str,
    gt_events: list[str],
    gt_objects: list[str],
    judge_fn: Callable[[str, str, str], dict[str, Any]],
    judge_model_id: str = DEFAULT_MODEL_ID,
    max_new_tokens: int = 2048,
    max_retries: int = 2,
    empty_extraction_policy: str = "NA_WITH_COVERAGE_DISCLOSURE",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a single (caption, reference) pair with bounded retries and full raw logging.

    `judge_fn(stage, system_prompt, user_prompt)` returns:
      `{"text": str, "finish_reason": str|None, "output_tokens": int|None}`.

    `empty_extraction_policy`:
      - `"NA_WITH_COVERAGE_DISCLOSURE"` (default): valid empty extraction `[]` yields precision=None
        with status=`VALID_EMPTY_EXTRACTION` (NEVER 1.0!).
      - `"ZERO"`: valid empty extraction `[]` yields precision=0.0 with status=`VALID_EMPTY_EXTRACTION`.
    """
    if empty_extraction_policy not in ("NA_WITH_COVERAGE_DISCLOSURE", "ZERO"):
        raise ValueError(f"Unsupported empty_extraction_policy={empty_extraction_policy!r}")

    cap_sha = sha256_text(caption)
    ref_sha = sha256_text(reference_caption + "|" + json.dumps(gt_events, sort_keys=True) + "|" + json.dumps(gt_objects, sort_keys=True))
    raw_calls: list[dict[str, Any]] = []

    def _call_with_retry(stage: str, user_prompt: str, parser_fn: Callable[[dict[str, Any]], tuple[dict[str, Any], bool]]) -> dict[str, Any]:
        ck = make_cache_key(judge_model_id, stage, cap_sha, ref_sha, max_new_tokens)
        last_parsed: dict[str, Any] = {}
        for attempt in range(max_retries + 1):
            p = user_prompt if attempt == 0 else (user_prompt + "\nReturn ONLY strict valid JSON matching the exact schema and length; no markdown or extra text.")
            resp = judge_fn(stage, SYSTEM, p)
            parsed, ok = parser_fn(resp)
            raw_calls.append({
                "stage": stage,
                "attempt": attempt,
                "cache_key": ck,
                "judge_model_id": judge_model_id,
                "prompt_version": PROMPT_VERSION,
                "max_new_tokens": max_new_tokens,
                "prompt_sha256": sha256_text(p),
                "raw_text": resp.get("text"),
                "finish_reason": resp.get("finish_reason"),
                "output_tokens": resp.get("output_tokens"),
                "parsed_status": parsed.get("status"),
                "ok": ok,
                "utc": utcnow(),
            })
            last_parsed = parsed
            if ok:
                return parsed
        return last_parsed

    # 1. Extract predicted events & objects
    ex_ev = _call_with_retry(
        "extract_events",
        EXTRACT_EVENTS_PROMPT.format(caption=caption),
        lambda r: (
            p := parse_extracted_list(r.get("text", ""), "events", r.get("finish_reason"), r.get("output_tokens"), max_new_tokens),
            p["status"] in ("OK_SCORED", "VALID_EMPTY_EXTRACTION"),
        ),
    )
    ex_ob = _call_with_retry(
        "extract_objects",
        EXTRACT_OBJECTS_PROMPT.format(caption=caption),
        lambda r: (
            p := parse_extracted_list(r.get("text", ""), "objects", r.get("finish_reason"), r.get("output_tokens"), max_new_tokens),
            p["status"] in ("OK_SCORED", "VALID_EMPTY_EXTRACTION"),
        ),
    )

    # 2. Recall (GT elements vs predicted caption)
    if gt_events:
        ev_rec = _call_with_retry(
            "events_recall",
            EVENTS_REL_PROMPT.format(prediction=caption, events=json.dumps(gt_events, ensure_ascii=False)),
            lambda r: (
                p := parse_nli_result(r.get("text", ""), "events", len(gt_events), r.get("finish_reason"), r.get("output_tokens"), max_new_tokens),
                p["status"] in ("OK_SCORED", "OK_ZERO_MATCH"),
            ),
        )
    else:
        ev_rec = {"score": None, "status": "NO_REFERENCE_FACTS", "truncated": False}

    if gt_objects:
        ob_rec = _call_with_retry(
            "objects_recall",
            OBJECTS_REL_PROMPT.format(prediction=caption, objects=json.dumps(gt_objects, ensure_ascii=False)),
            lambda r: (
                p := parse_nli_result(r.get("text", ""), "objects", len(gt_objects), r.get("finish_reason"), r.get("output_tokens"), max_new_tokens),
                p["status"] in ("OK_SCORED", "OK_ZERO_MATCH"),
            ),
        )
    else:
        ob_rec = {"score": None, "status": "NO_REFERENCE_FACTS", "truncated": False}

    # 3. Precision (predicted elements vs GT reference caption) — NEVER assigns 1.0 on failure or empty!
    def _score_precision(ex_res: dict[str, Any], stage: str, key: str, tmpl: str) -> dict[str, Any]:
        if ex_res["status"] in ("EXTRACTION_PARSE_FAILURE", "OUTPUT_TRUNCATED"):
            return {"score": None, "status": ex_res["status"], "truncated": ex_res.get("truncated", False)}
        if ex_res["status"] == "VALID_EMPTY_EXTRACTION":
            val = 0.0 if empty_extraction_policy == "ZERO" else None
            return {"score": val, "status": "VALID_EMPTY_EXTRACTION", "truncated": False}
        pred_list = ex_res["items"]
        kw = {key: json.dumps(pred_list, ensure_ascii=False)}
        return _call_with_retry(
            stage,
            tmpl.format(prediction=reference_caption, **kw),
            lambda r: (
                p := parse_nli_result(r.get("text", ""), key, len(pred_list), r.get("finish_reason"), r.get("output_tokens"), max_new_tokens),
                p["status"] in ("OK_SCORED", "OK_ZERO_MATCH"),
            ),
        )

    ev_prec = _score_precision(ex_ev, "events_precision", "events", EVENTS_REL_PROMPT)
    ob_prec = _score_precision(ex_ob, "objects_precision", "objects", OBJECTS_REL_PROMPT)

    ef1 = compute_f1(ev_rec["score"], ev_prec["score"])
    of1 = compute_f1(ob_rec["score"], ob_prec["score"])
    capst = (ef1 + of1) / 2.0 if (ef1 is not None and of1 is not None) else None

    statuses = {
        "extract_events": ex_ev["status"],
        "extract_objects": ex_ob["status"],
        "events_recall": ev_rec["status"],
        "events_precision": ev_prec["status"],
        "objects_recall": ob_rec["status"],
        "objects_precision": ob_prec["status"],
    }
    failure_states = {"EXTRACTION_PARSE_FAILURE", "NLI_JSON_PARSE_FAILURE", "OUTPUT_TRUNCATED"}
    has_failure = any(s in failure_states for s in statuses.values())
    trunc_any = any(s == "OUTPUT_TRUNCATED" for s in statuses.values())

    record = {
        "events_recall": ev_rec["score"],
        "events_precision": ev_prec["score"],
        "events_f1": ef1,
        "objects_recall": ob_rec["score"],
        "objects_precision": ob_prec["score"],
        "objects_f1": of1,
        "capst_mean_f1": capst,
        "pred_events": ex_ev["items"],
        "pred_objects": ex_ob["items"],
        "component_statuses": statuses,
        "empty_extraction_policy": empty_extraction_policy,
        "has_any_failure": has_failure,
        "truncation_detected": trunc_any,
        "metric_label": "LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA_FIXED_V3_CLEAN",
        "official_metric": False,
        "judge_model_id": judge_model_id,
    }
    return record, raw_calls


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal-candidates", type=Path, required=True)
    ap.add_argument("--carebench-meta", type=Path, required=True)
    ap.add_argument("--predictions", action="append", required=True, help="family:model_tag:path")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--empty-extraction-policy", choices=["NA_WITH_COVERAGE_DISCLOSURE", "ZERO"], default="NA_WITH_COVERAGE_DISCLOSURE")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    candidates = {str(r["query_id"]): r for r in [json.loads(l) for l in args.formal_candidates.read_text(encoding="utf-8").splitlines() if l.strip()]}
    meta = {r["video"]: r for r in json.loads(args.carebench_meta.read_text(encoding="utf-8"))}
    for qid, c in candidates.items():
        m = meta.get(Path(c.get("video_path", "")).name, {})
        c["_events"] = m.get("events") if isinstance(m.get("events"), list) else []
        c["_objects"] = m.get("objects") if isinstance(m.get("objects"), list) else []

    rows = []
    for spec in args.predictions:
        fam, tag, p = spec.split(":", 2)
        for row in [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]:
            c = candidates.get(str(row.get("query_id", "")))
            if not c:
                continue
            rows.append({
                "family": fam,
                "model_id": str(row.get("model_id", tag)),
                "arm": str(row.get("arm", "UNKNOWN")),
                "query_id": str(row["query_id"]),
                "caption": str(row.get("caption", "")).strip(),
                "reference_caption": str(c.get("reference_caption", "")).strip(),
                "events": list(c.get("_events") or []),
                "objects": list(c.get("_objects") or []),
            })
    if args.limit:
        rows = rows[: args.limit]

    if args.dry_run:
        (args.out_dir / "CAPST_DRY_RUN.json").write_text(
            json.dumps({"status": "DRY_RUN", "n_rows": len(rows), "max_new_tokens": args.max_new_tokens,
                        "empty_extraction_policy": args.empty_extraction_policy}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"status": "DRY_RUN", "n_rows": len(rows)}))
        return 0

    # Real GPU execution via vLLM
    repo_q2 = Path(__file__).resolve().parents[2]
    if str(repo_q2) not in sys.path:
        sys.path.insert(0, str(repo_q2))
    from uarcap_q2.common.gpu_lock import GPULockConfig, acquire_cooperative_gpu_lock
    from vllm import LLM, SamplingParams

    lock_cfg = GPULockConfig(lock_path=Path(GPU_LOCK), run_id="v3_clean_capst_local", gpu_uuid=GPU_UUID,
                             require_nvidia_smi_idle=True, sidecar_dir=args.out_dir)
    raw_log = args.out_dir / "raw_judge_calls.jsonl"
    out_jsonl = args.out_dir / "capst_local_clean_per_item.jsonl"
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    t0 = time.time()

    with acquire_cooperative_gpu_lock(lock_cfg):
        llm = LLM(model=args.model_path, gpu_memory_utilization=args.gpu_mem,
                  max_model_len=args.max_model_len, max_num_seqs=16, seed=42)
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens, seed=42)

        def _vllm_judge(stage: str, sys_p: str, usr_p: str) -> dict[str, Any]:
            outs = llm.chat([[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]], sampling_params=sp, use_tqdm=False)
            o0 = outs[0].outputs[0]
            return {"text": o0.text, "finish_reason": getattr(o0, "finish_reason", None), "output_tokens": len(getattr(o0, "token_ids", []) or [])}

        with raw_log.open("w", encoding="utf-8", newline="\n") as rf, out_jsonl.open("w", encoding="utf-8", newline="\n") as of:
            for r in rows:
                ck = (sha256_text(r["caption"]), sha256_text(r["reference_caption"] + json.dumps(r["events"]) + json.dumps(r["objects"])))
                if ck not in cache:
                    rec, calls = evaluate_capst_single(
                        caption=r["caption"],
                        reference_caption=r["reference_caption"],
                        gt_events=r["events"],
                        gt_objects=r["objects"],
                        judge_fn=_vllm_judge,
                        judge_model_id=args.model_id,
                        max_new_tokens=args.max_new_tokens,
                        max_retries=args.max_retries,
                        empty_extraction_policy=args.empty_extraction_policy,
                    )
                    cache[ck] = rec
                    for c in calls:
                        rf.write(json.dumps({"query_id": r["query_id"], **c}, ensure_ascii=False) + "\n")
                    rf.flush()
                of.write(json.dumps({
                    "family": r["family"],
                    "model_id": r["model_id"],
                    "arm": r["arm"],
                    "query_id": r["query_id"],
                    **cache[ck],
                }, ensure_ascii=False) + "\n")
                of.flush()
        try:
            llm.shutdown()  # type: ignore[attr-defined]
        except Exception:
            pass

    summary = {
        "schema": "uarcap_q2_v3_clean.capst_local_summary.v1",
        "status": "COMPLETED",
        "n_rows": len(rows),
        "n_unique_pairs": len(cache),
        "n_rows_with_any_failure": sum(1 for v in cache.values() if v["has_any_failure"]),
        "n_rows_truncated": sum(1 for v in cache.values() if v["truncation_detected"]),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "CAPST_LOCAL_CLEAN_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
