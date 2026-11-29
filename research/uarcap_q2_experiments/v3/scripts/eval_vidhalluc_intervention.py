#!/usr/bin/env python3
"""Score and analyze the frozen V3 VidHalluc ACH intervention.

Primary outcomes are closed-form MCQ accuracy against official VidHalluc answers.
Parse failures and generation errors remain in the denominator (treated as incorrect);
sensitivity bounds excluding them are reported separately.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path
from typing import Any

CONDITIONS = ["A0", "NEU", "NEG", "POS_EXTERNAL", "POS_ORACLE_SELF"]
CONTRASTS = [("NEG", "A0"), ("NEG", "NEU"), ("POS_EXTERNAL", "A0"), ("POS_EXTERNAL", "NEU"),
             ("POS_ORACLE_SELF", "A0"), ("NEU", "A0")]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def latest_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """Keep the latest successful row per (item_id, condition); keep errors only if no success."""
    out: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (str(r.get("item_id")), str(r.get("condition")))
        prev = out.get(key)
        if prev is None or (r.get("ok") and not prev.get("ok")):
            out[key] = r
    return out


def exact_binom_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided exact binomial p at p=0.5
    p = 0.0
    for i in range(k + 1):
        p += math.comb(n, i)
    return min(1.0, 2.0 * p / (2 ** n))


def bootstrap_ci(values: list[float], n_boot: int = 4000, seed: int = 20261129) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot) - 1]
    return lo, hi


def cluster_bootstrap_ci(pairs: list[tuple[str, float]], n_boot: int = 3000, seed: int = 20261129) -> tuple[float, float]:
    """pairs = (source_id, per-item difference). Resample sources with replacement."""
    if not pairs:
        return (float("nan"), float("nan"))
    by_src: dict[str, list[float]] = collections.defaultdict(list)
    for s, v in pairs:
        by_src[s].append(v)
    srcs = sorted(by_src)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        picked = [srcs[rng.randrange(len(srcs))] for _ in range(len(srcs))]
        vals = [v for s in picked for v in by_src[s]]
        means.append(sum(vals) / len(vals) if vals else 0.0)
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - i)))
        out[k] = adj
        prev = adj
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items = {r["item_id"]: r for r in read_jsonl(args.manifest)}
    rows = latest_rows(read_jsonl(args.predictions))

    # Build item x condition outcome table.  Missing/error = incorrect primary.
    item_ids = sorted({it for it, c in rows})
    table: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for (it, c), r in rows.items():
        table[it][c] = r

    def outcome(it: str, c: str) -> tuple[bool, bool, bool]:
        """(correct_primary, parse_ok, error)."""
        r = table.get(it, {}).get(c)
        if not r:
            return (False, False, True)
        if not r.get("ok"):
            return (False, False, True)
        parse_ok = r.get("parsed_letter") is not None
        return (bool(r.get("is_correct")) and parse_ok, parse_ok, False)

    summary: dict[str, Any] = {
        "schema": "uarcap_q2_v3.vidhalluc_intervention_results.v1",
        "manifest": str(args.manifest),
        "predictions": str(args.predictions),
        "n_items_with_any_row": len(item_ids),
        "n_manifest_items": len(items),
        "conditions": {},
        "contrasts": {},
    }

    for c in CONDITIONS:
        vals = [outcome(it, c) for it in item_ids if c in table.get(it, {})]
        if not vals:
            continue
        n = len(vals)
        correct = sum(1 for v in vals if v[0])
        parse_ok = sum(1 for v in vals if v[1])
        errors = sum(1 for v in vals if v[2])
        summary["conditions"][c] = {
            "n": n,
            "correct": correct,
            "accuracy_primary": round(correct / n, 6),
            "parse_ok": parse_ok,
            "parse_fail": n - parse_ok,
            "generation_errors": errors,
            "accuracy_parse_ok_only": round(correct / parse_ok, 6) if parse_ok else None,
            "accuracy_bounds": {
                "lower_all_parse_fail_incorrect": round(correct / n, 6),
                "upper_all_parse_fail_correct": round((correct + (n - parse_ok)) / n, 6),
            },
        }

    # Paired contrasts on items present in both conditions.
    pvals = {}
    for a, b in CONTRASTS:
        pairs = []
        b01 = 0
        c10 = 0
        for it in item_ids:
            if a not in table.get(it, {}) or b not in table.get(it, {}):
                continue
            ya = outcome(it, a)[0]
            yb = outcome(it, b)[0]
            pairs.append((items.get(it, {}).get("source_id", it), float(ya) - float(yb)))
            if ya and not yb:
                b01 += 1
            if yb and not ya:
                c10 += 1
        if not pairs:
            continue
        diffs = [v for _, v in pairs]
        lo, hi = bootstrap_ci(diffs)
        slo, shi = cluster_bootstrap_ci(pairs)
        p = exact_binom_two_sided(b01, c10)
        key = f"{a}_minus_{b}"
        pvals[key] = p
        summary["contrasts"][key] = {
            "n_pairs": len(diffs),
            "mean_difference": round(sum(diffs) / len(diffs), 6),
            "ci95_item_bootstrap": [round(lo, 6), round(hi, 6)],
            "ci95_source_cluster_bootstrap": [round(slo, 6), round(shi, 6)],
            "discordant_a_correct_b_wrong": b01,
            "discordant_a_wrong_b_correct": c10,
            "mcnemar_exact_p": p,
        }
    adj = holm(pvals)
    for k, v in adj.items():
        summary["contrasts"][k]["holm_adjusted_p"] = v

    # Transition matrices relative to A0.
    transitions = {}
    for c in CONDITIONS:
        if c == "A0":
            continue
        mat = collections.Counter()
        for it in item_ids:
            if "A0" not in table.get(it, {}) or c not in table.get(it, {}):
                continue
            a0 = outcome(it, "A0")[0]
            y = outcome(it, c)[0]
            mat[("A0_correct" if a0 else "A0_wrong", f"{c}_correct" if y else f"{c}_wrong")] += 1
        transitions[c] = {f"{k[0]}->{k[1]}": v for k, v in sorted(mat.items())}
    summary["transitions_vs_A0"] = transitions

    # Known-wrong option selection:
    # for items where the negative action is one of the presented options,
    # how often is that exact option selected under NEG vs A0?
    kw = {}
    for c in ("A0", "NEG"):
        n = 0
        selected = 0
        for it in item_ids:
            rec = items.get(it)
            r = table.get(it, {}).get(c)
            if not rec or not r or not r.get("ok"):
                continue
            neg_text = str(rec.get("negative_action", "")).strip().lower()
            presented = {k: str(v).strip().lower() for k, v in rec.get("presented_choices", {}).items()}
            letters = [k for k, v in presented.items() if v == neg_text]
            if not letters:
                continue
            n += 1
            if r.get("parsed_letter") in letters:
                selected += 1
        kw[c] = {"n_with_negative_option": n, "n_selected_negative_option": selected,
                 "rate": round(selected / n, 6) if n else None}
    summary["known_wrong_option_selection"] = kw

    # Frame padding / pair relation strata (accuracy by condition within each stratum).
    strata = {}
    for field in ("pair_relation",):
        out = {}
        for val in sorted({str(items.get(it, {}).get(field)) for it in item_ids}):
            sub = [it for it in item_ids if str(items.get(it, {}).get(field)) == val]
            out[val] = {}
            for c in CONDITIONS:
                vals = [outcome(it, c)[0] for it in sub if c in table.get(it, {})]
                if vals:
                    out[val][c] = {"n": len(vals), "accuracy": round(sum(vals) / len(vals), 6)}
        strata[field] = out
    padding = {"padded": [], "not_padded": []}
    for it in item_ids:
        r = table.get(it, {}).get("A0") or next(iter(table.get(it, {}).values()), None)
        fm = (r or {}).get("frame_meta", {})
        key = "padded" if fm.get("padding_repeated") else "not_padded"
        padding[key].append(it)
    strata["frame_padding"] = {
        k: {c: {"n": len([it for it in v if c in table.get(it, {})]),
               "accuracy": (round(sum(outcome(it, c)[0] for it in v if c in table.get(it, {})) /
                                  max(1, len([it for it in v if c in table.get(it, {})])), 6))}
            for c in CONDITIONS if any(c in table.get(it, {}) for it in v)}
        for k, v in padding.items() if v
    }
    summary["strata"] = strata

    (args.out_dir / "V3_VIDHALLUC_INTERVENTION_RESULTS.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    md = ["# VidHalluc ACH V3 intervention results", "",
          "Closed-form MCQ accuracy against official VidHalluc answers. Missing rows and parse failures are counted as incorrect in the primary outcome; bounds are reported.", "",
          "## Accuracy by condition", "", "| Condition | n | Correct | Accuracy | Parse fail | Errors |", "|---|---|---|---|---|---|"]
    for c, s in summary["conditions"].items():
        md.append(f"| {c} | {s['n']} | {s['correct']} | {s['accuracy_primary']:.4f} | {s['parse_fail']} | {s['generation_errors']} |")
    md += ["", "## Paired contrasts", "", "| Contrast | n pairs | Difference | 95% CI (item) | 95% CI (source cluster) | McNemar p | Holm p |", "|---|---|---|---|---|---|---|"]
    for k, s in summary["contrasts"].items():
        md.append(f"| {k} | {s['n_pairs']} | {s['mean_difference']:+.4f} | [{s['ci95_item_bootstrap'][0]:+.4f}, {s['ci95_item_bootstrap'][1]:+.4f}] | "
                  f"[{s['ci95_source_cluster_bootstrap'][0]:+.4f}, {s['ci95_source_cluster_bootstrap'][1]:+.4f}] | {s['mcnemar_exact_p']:.4g} | {s.get('holm_adjusted_p', float('nan')):.4g} |")
    md += ["", "## Known-wrong option selection", "", json.dumps(kw, indent=2), "",
           "## Transitions vs A0", "", json.dumps(transitions, indent=2), "",
           "## Interpretation limits", "",
           "- NEG is a controlled intervention built from the paired clip's official action, not a natural retrieval error rate.",
           "- POS_EXTERNAL is available only for a subset; POS_ORACLE_SELF is a positive control, not external retrieval.",
           "- VidHalluc ACH official truth covers the action dimension only in the released files used here."]
    (args.out_dir / "V3_VIDHALLUC_INTERVENTION_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({k: summary["conditions"].get(k, {}).get("accuracy_primary") for k in CONDITIONS}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
