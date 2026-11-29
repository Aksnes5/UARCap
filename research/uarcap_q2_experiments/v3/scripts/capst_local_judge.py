#!/usr/bin/env python3
"""Locally reproduced CaReBench CapST metric with the official prompts and scoring.

This is NOT the official GPT-4 CapST number.  The official repository calls an Azure
GPT endpoint and does not release a local metric implementation.  We reproduce the
official `utils/dream_gpt.py` prompts and scoring rules with an existing local judge
(Gemma-3-27B-FP8 by default) and label every output LOCALLY_REPRODUCED_CAPST.

Scoring (official logic):
  events recall   = fraction of GT events entailed by the prediction
  events precision= fraction of predicted events entailed by the GT caption
  objects recall / precision likewise
  F1 = 2 R P / (R + P)
  CapST = mean(event F1, object F1)  [report both components separately too]

Run inside the existing BN vLLM environment.
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO = "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEFAULT_MODEL = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Jnh_rag/models_campaign/M04_gemma3_27b"
DEFAULT_MODEL_ID = "RedHatAI/gemma-3-27b-it-FP8-dynamic"
GPU_LOCK = "/home/bn/videoufo_research/gpu.lock"
GPU_UUID = "GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d"

EXTRACT_EVENTS_PROMPT = (
    "Below is a description of a video clip:\nVideo Description: {caption}\n\n"
    "Extract at most 10 key events from the above video description paragraph. Requirements\n:"
    "- An event must include an action, motion or movement (NOT STATIC INFORMATION). DON'T repeat same events.\n"
    "- Every event is represented by a brief sentence within 10 words, with a subject, a predicate and optionally an object, avoid unnecessary appearance descriptions.\n"
    "- Every event must be atomic, meaning that it cannot be further split into multiple events.\n"
    "- Scene cuts and camera motions are NOT events.\n"
    "- Substitute pronouns by the nouns they refer to.\n\n"
    "Please generate the response in the form of a Python dictionary string with keys \"events\". The value of \"events\" is a List(str), of which each item is an event. "
    "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. "
    "For example, your response should look like this: {{\"events\": [event1, event2, ...]}}"
)
EXTRACT_OBJECTS_PROMPT = (
    "Below is a description of a video clip:\nVideo Description: {caption}\n\n"
    "Extract at most 10 key objects from the above video description paragraph. Requirements\n:"
    "- Replace pronouns with the nouns they refer to based on the context.\n"
    "- An object must be described with its attributes within 10 words (e.g., color, size, shape, material).\n"
    " - If an object has multiple attributes, split it into multiple objects, each with a single attribute. (e.g., \"an old man with white hair and a white beard\" can be divided into \"an old man with white hair\" and \"an old man with a white beard\".)"
    "- Every object is represented by a brief sentence starting with \"There is/are\", including its attributes.\n"
    "- Every object description must be atomic, meaning that it cannot be further split into multiple descriptions, and each object must be distinctly distinguishable from one another.\n"
    "- Atmosphere, music, sounds, scene cuts, camera motions, and actions are NOT objects.\n\n"
    "Please generate the response in the form of a Python dictionary string with the key \"objects\". The value of \"objects\" is a List(str), of which each item is an object description."
    "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string."
    "For example, your response should look like this: {{\"objects\": [\"There is ...\", \"There is ...\", ...]}}"
)
EVENTS_REL_PROMPT = (
    "Given a video description and a list of events. For each event, classify the relationship between the video description and the event into three classes: entailment, neutral, contradiction.\n"
    "- \"entailment\" means that the video description entails the event.\n"
    "- \"contradiction\" means that some detail in the video description contradicts with the event.\n"
    "- \"neutral\" means that the relationship is neither \"entailment\" or \"contradiction\".\n\n"
    "Video Description:\n{prediction}\n\n"
    "Events: {events}\n\n"
    "Output a JSON formed as:\n{{\n  \"events\": [\n    {{\"event\": \"copy an event here\", \"relationship\": \"put class name here\",  \"reason\": \"give your reason here\"}},\n    ...\n  ]\n}}\n\n"
    "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only output the JSON. Output:"
)
OBJECTS_REL_PROMPT = (
    "Given a video description and a list of objects. For each object, classify the relationship between the video description and the object into three classes: entailment, neutral, contradiction.\n"
    "- \"entailment\" means that the video description entails the object.\n"
    "- \"contradiction\" means that some detail in the video description contradicts with the object.\n"
    "- \"neutral\" means that the relationship is neither \"entailment\" or \"contradiction\".\n\n"
    "Video Description:\n{prediction}\n\n"
    "Objects: {objects}\n\n"
    "Output a JSON formed as:\n{{\n  \"objects\": [\n    {{\"object\": \"copy an object here\", \"relationship\": \"put class name here\",  \"reason\": \"give your reason here\"}},\n    ...\n  ]\n}}\n\n"
    "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only output the JSON. Output:"
)
SYSTEM = "You are a precise JSON-only evaluator. Follow the requested output format exactly."


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def parse_jsonish(raw: str) -> Any:
    s = str(raw or "").strip()
    s = re.sub(r"^```(?:json|python)?", "", s, flags=re.I).strip()
    s = re.sub(r"```$", "", s).strip()
    # Strip a leading think block if the judge ignored the instruction.
    s = re.sub(r"^<think>.*?</think>\s*", "", s, flags=re.S | re.I).strip()
    for cand in (s, s[s.find("{"): s.rfind("}") + 1] if "{" in s and "}" in s else ""):
        if not cand:
            continue
        try:
            return json.loads(cand)
        except Exception:
            try:
                import ast
                return ast.literal_eval(cand)
            except Exception:
                pass
    return None


def extract_items(raw: str, key: str) -> list[str] | None:
    obj = parse_jsonish(raw)
    if not isinstance(obj, dict) or key not in obj:
        return None
    val = obj[key]
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        return None
    return val


def nli_score(raw: str, key: str, expected_len: int, is_precision: bool) -> tuple[float | None, bool]:
    """Return (recall/precision fraction of entailment, parse_ok).

    Official code uses is_recall=True for both directions (strict entailment only).
    We follow that exactly.
    """
    obj = parse_jsonish(raw)
    if not isinstance(obj, dict) or key not in obj:
        return None, False
    items = obj[key]
    if not isinstance(items, list):
        return None, False
    if expected_len == 0:
        return 1.0, True
    if len(items) != expected_len:
        return None, False
    hit = 0
    for it in items:
        if not isinstance(it, dict):
            return None, False
        rel = str(it.get("relationship", "")).strip().lower()
        if rel not in ("entailment", "neutral", "contradiction"):
            return None, False
        if rel == "entailment":
            hit += 1
    return hit / expected_len, True


def f1(r: float | None, p: float | None) -> float | None:
    if r is None or p is None or (r + p) == 0:
        return 0.0 if r is not None and p is not None else None
    return 2 * r * p / (r + p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal-candidates", type=Path, required=True)
    ap.add_argument("--carebench-meta", type=Path, default=Path("/home/bn/uarcap_q2_runtime/data/carebench/json/metadata.json"))
    ap.add_argument("--predictions", action="append", required=True, help="family:model_tag:path")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--chunk", type=int, default=32, help="captions per judge batch (6 prompts each)")
    ap.add_argument("--limit", type=int, default=0, help="cap per prediction group for smoke")
    ap.add_argument("--skip-length", action="store_true")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidates = {r["query_id"]: r for r in read_jsonl(args.formal_candidates)}
    meta = {r["video"]: r for r in json.loads(args.carebench_meta.read_text(encoding="utf-8"))}
    # Attach reference events/objects by video basename.
    for qid, c in candidates.items():
        video = Path(c.get("video_path", "")).name
        m = meta.get(video, {})
        c["_events"] = m.get("events") if isinstance(m.get("events"), list) else []
        c["_objects"] = m.get("objects") if isinstance(m.get("objects"), list) else []

    rows: list[dict] = []
    for spec in args.predictions:
        fam, tag, path = spec.split(":", 2)
        preds = read_jsonl(Path(path))
        if args.skip_length and fam == "length":
            continue
        for p in preds:
            qid = str(p.get("query_id", ""))
            c = candidates.get(qid)
            if not c:
                continue
            rows.append({
                "family": fam, "model_id": str(p.get("model_id", tag)), "arm": str(p.get("arm", "UNKNOWN")),
                "query_id": qid, "caption": str(p.get("caption", "")).strip(),
                "reference_caption": str(c.get("reference_caption", "")).strip(),
                "events": list(c.get("_events") or []), "objects": list(c.get("_objects") or []),
                "parent_video_id": c.get("parent_video_id"), "category": c.get("category"),
            })
    if args.limit:
        # limit per (family, model, arm)
        grouped = collections.defaultdict(list)
        for r in rows:
            grouped[(r["family"], r["model_id"], r["arm"])].append(r)
        rows = [x for v in grouped.values() for x in v[: args.limit]]
    for r in rows:
        r["_caption_sha"] = sha(r["caption"])
        r["_ref_sha"] = sha(r["reference_caption"] + "|" + json.dumps(r["events"], sort_keys=True) + "|" + json.dumps(r["objects"], sort_keys=True))

    # Deduplicate identical (caption, reference) pairs to reduce judge calls.
    unique: dict[tuple[str, str], dict] = {}
    for r in rows:
        unique.setdefault((r["_caption_sha"], r["_ref_sha"]), r)
    uniq_rows = list(unique.values())

    from uarcap_q2.common.gpu_lock import GPULockConfig, acquire_cooperative_gpu_lock
    from uarcap_q2.evaluators.backends import JudgeBackendConfig, LocalVLLMJudgeBackend

    backend = LocalVLLMJudgeBackend(JudgeBackendConfig(
        backend_type="vllm_offline", model_id=args.model_id, model_family="gemma",
        local_model_path=args.model_path, temperature=0.0, max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem, language_model_only=True,
    ))
    lock_cfg = GPULockConfig(lock_path=Path(GPU_LOCK), run_id="v3_capst_local", gpu_uuid=GPU_UUID,
                             require_nvidia_smi_idle=True, sidecar_dir=args.out_dir)

    results: dict[tuple[str, str], dict] = {}
    t0 = time.time()
    n_calls = 0
    n_parse_fail = 0
    peak_vram = 0

    def run_chunk(chunk: list[dict]) -> None:
        nonlocal n_calls, n_parse_fail
        prompts: list[tuple[str, str]] = []
        plan: list[tuple[dict, str, int, str]] = []
        for r in chunk:
            cap = r["caption"]
            prompts.append((SYSTEM, EXTRACT_EVENTS_PROMPT.format(caption=cap)))
            plan.append((r, "extract_events", 0, ""))
            prompts.append((SYSTEM, EXTRACT_OBJECTS_PROMPT.format(caption=cap)))
            plan.append((r, "extract_objects", 0, ""))
        outs = backend.complete_batch(prompts)
        n_calls += len(prompts)
        extracted: dict[str, dict] = {}
        for (r, kind, _, _), raw in zip(plan, outs):
            key = r["_caption_sha"]
            extracted.setdefault(key, {})[kind] = raw
        prompts2: list[tuple[str, str]] = []
        plan2: list[tuple[dict, str, int, str]] = []
        for r in chunk:
            ex = extracted.get(r["_caption_sha"], {})
            pe = extract_items(ex.get("extract_events", ""), "events")
            po = extract_items(ex.get("extract_objects", ""), "objects")
            if pe is None:
                n_parse_fail += 1
                pe = []
            if po is None:
                n_parse_fail += 1
                po = []
            # recall: GT elements checked against the prediction description
            if r["events"]:
                prompts2.append((SYSTEM, EVENTS_REL_PROMPT.format(prediction=r["caption"], events=json.dumps(r["events"], ensure_ascii=False))))
                plan2.append((r, "events_recall", len(r["events"]), ""))
            else:
                plan2.append((r, "events_recall", 0, "1.0"))
            if r["objects"]:
                prompts2.append((SYSTEM, OBJECTS_REL_PROMPT.format(prediction=r["caption"], objects=json.dumps(r["objects"], ensure_ascii=False))))
                plan2.append((r, "objects_recall", len(r["objects"]), ""))
            else:
                plan2.append((r, "objects_recall", 0, "1.0"))
            # precision: predicted elements checked against the GT caption
            if pe:
                prompts2.append((SYSTEM, EVENTS_REL_PROMPT.format(prediction=r["reference_caption"], events=json.dumps(pe, ensure_ascii=False))))
                plan2.append((r, "events_precision", len(pe), ""))
            else:
                plan2.append((r, "events_precision", 0, "1.0"))
            if po:
                prompts2.append((SYSTEM, OBJECTS_REL_PROMPT.format(prediction=r["reference_caption"], objects=json.dumps(po, ensure_ascii=False))))
                plan2.append((r, "objects_precision", len(po), ""))
            else:
                plan2.append((r, "objects_precision", 0, "1.0"))
            r["_pred_events"] = pe
            r["_pred_objects"] = po
        outs2 = backend.complete_batch(prompts2) if prompts2 else []
        n_calls += len(prompts2)
        scores = collections.defaultdict(dict)
        retry_prompts: list[tuple[str, str]] = []
        retry_plan: list[tuple[dict, str, int, str]] = []
        pidx = 0
        for (r, kind, expected, literal) in plan2:
            if literal:
                val = float(literal)
            else:
                raw = outs2[pidx] if pidx < len(outs2) else ""
                prompt = prompts2[pidx]
                pidx += 1
                val, ok = nli_score(raw, "events" if kind.startswith("events") else "objects", expected, "precision" in kind)
                if not ok:
                    retry_prompts.append((SYSTEM, (prompt[1] if isinstance(prompt, tuple) else str(prompt)) + "\nReturn only valid JSON in the requested schema; no markdown, no explanation."))
                    retry_plan.append((r, kind, expected, ""))
                    val = None
            scores[(r["_caption_sha"], r["_ref_sha"])][kind] = val
        if retry_prompts:
            outs3 = backend.complete_batch(retry_prompts)
            n_calls += len(retry_prompts)
            for (r, kind, expected, _), raw in zip(retry_plan, outs3):
                val, ok = nli_score(raw, "events" if kind.startswith("events") else "objects", expected, "precision" in kind)
                if not ok:
                    n_parse_fail += 1
                scores[(r["_caption_sha"], r["_ref_sha"])][kind] = val
        for r in chunk:
            s = scores.get((r["_caption_sha"], r["_ref_sha"]), {})
            er, ep = s.get("events_recall"), s.get("events_precision")
            orr, op = s.get("objects_recall"), s.get("objects_precision")
            ef, of = f1(er, ep), f1(orr, op)
            capst = (ef + of) / 2 if ef is not None and of is not None else None
            results[(r["_caption_sha"], r["_ref_sha"])] = {
                "events_recall": er, "events_precision": ep, "events_f1": ef,
                "objects_recall": orr, "objects_precision": op, "objects_f1": of,
                "capst_mean_f1": capst,
                "pred_events": r.get("_pred_events"), "pred_objects": r.get("_pred_objects"),
            }

    try:
        with acquire_cooperative_gpu_lock(lock_cfg):
            for i in range(0, len(uniq_rows), args.chunk):
                run_chunk(uniq_rows[i: i + args.chunk])
                try:
                    import subprocess
                    used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]
                    peak_vram = max(peak_vram, int(used))
                except Exception:
                    pass
                print(json.dumps({"chunk": i // args.chunk, "n_chunks": (len(uniq_rows) + args.chunk - 1) // args.chunk,
                                  "n_unique_captions": len(uniq_rows), "n_calls": n_calls,
                                  "parse_fail": n_parse_fail, "elapsed_sec": round(time.time() - t0, 1)}), flush=True)
                (args.out_dir / "CAPST_LOCAL_PROGRESS.json").write_text(json.dumps({
                    "done_chunks": i // args.chunk + 1, "n_chunks": (len(uniq_rows) + args.chunk - 1) // args.chunk,
                    "n_calls": n_calls, "parse_fail": n_parse_fail, "updated_utc": utcnow(),
                }, indent=2), encoding="utf-8")
    finally:
        try:
            backend._engine.shutdown()  # type: ignore[attr-defined]
        except Exception:
            pass

    out_rows = []
    for r in rows:
        s = results.get((r["_caption_sha"], r["_ref_sha"]), {})
        out_rows.append({
            "family": r["family"], "model_id": r["model_id"], "arm": r["arm"], "query_id": r["query_id"],
            "parent_video_id": r["parent_video_id"], "category": r["category"],
            "caption_words": len(r["caption"].split()),
            **{k: s.get(k) for k in ("events_recall", "events_precision", "events_f1",
                                     "objects_recall", "objects_precision", "objects_f1", "capst_mean_f1")},
            "metric_label": "LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA",
            "official_metric": False,
            "prompt_source": "MCG-NJU/CaReBench utils/dream_gpt.py (official prompts)",
            "judge_model_id": args.model_id,
        })
    with (args.out_dir / "capst_local_per_item.jsonl").open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    groups = collections.defaultdict(list)
    for r in out_rows:
        groups[(r["family"], r["model_id"], r["arm"])].append(r)
    summary = []
    for (fam, mid, arm), rs in sorted(groups.items()):
        def m(key):
            vals = [x[key] for x in rs if isinstance(x[key], (int, float))]
            return round(sum(vals) / len(vals), 6) if vals else None
        n_complete = sum(1 for x in rs if isinstance(x.get("capst_mean_f1"), (int, float)))
        summary.append({"family": fam, "model_id": mid, "arm": arm, "n": len(rs),
                        "n_complete_capst": n_complete,
                        "coverage": round(n_complete / len(rs), 6) if rs else None,
                        "events_recall": m("events_recall"), "events_precision": m("events_precision"),
                        "events_f1": m("events_f1"), "objects_recall": m("objects_recall"),
                        "objects_precision": m("objects_precision"), "objects_f1": m("objects_f1"),
                        "capst_mean_f1": m("capst_mean_f1"), "metric_label": "LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA"})
    receipt = {
        "schema": "uarcap_q2_v3.capst_local_summary.v1",
        "status": "COMPLETED",
        "utc": utcnow(),
        "judge_model_id": args.model_id,
        "judge_model_path": args.model_path,
        "metric_label": "LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA",
        "official_metric": False,
        "official_prompt_source": "https://github.com/MCG-NJU/CaReBench/blob/main/utils/dream_gpt.py",
        "n_rows": len(out_rows),
        "n_complete_capst": sum(1 for x in out_rows if isinstance(x.get("capst_mean_f1"), (int, float))),
        "n_unique_caption_reference_pairs": len(uniq_rows),
        "n_judge_calls": n_calls,
        "n_parse_fail": n_parse_fail,
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_mib": peak_vram,
        "summary": summary,
    }
    (args.out_dir / "CAPST_LOCAL_SUMMARY.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("status", "n_rows", "n_unique_caption_reference_pairs", "n_judge_calls", "n_parse_fail", "elapsed_sec")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
