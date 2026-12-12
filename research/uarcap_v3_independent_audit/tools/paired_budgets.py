"""Read-only audit of already materialized P2 inputs. Writes aggregates to stdout only.
Usage: python -B paired_budgets.py ORIGINAL QFES_DIR DB K TEST2990_TSV VICUNA_DIR PROMPT
Use the deployed uarcap_qfes package on PYTHONPATH. No model inference.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np


def unique(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"Duplicate key {k}")
        d[k] = v
    return d


def compare(counter, qids, original, arms, k):
    if len(qids) != len(set(qids)) or not set(qids) <= original.keys():
        raise ValueError("missing or repeated query")
    for name, data in arms.items():
        if set(qids) != data.keys():
            raise ValueError(name)
    costs, same = [], 0
    n = counter.count_full_prompt_tokens
    for q in qids:
        initial = original[q][0][:k]
        if len(initial) != k:
            raise ValueError(q)
        base = counter.base_template_tokens
        target = base + max(k * 4, round(.8 * max(1, n(initial) - base)))
        row = []
        for name, d in arms.items():
            c = d[q][0]
            if not (1 <= len(c) <= k) or (not name.startswith('f1') and len(c) != k):
                raise ValueError(name)
            if name.startswith('f1') and c != [v.strip() for v in initial[:len(c)]]:
                raise ValueError("not a prefix")
            row.append(n(c))
        same += arms["f4_visual_only"][q][0] == arms["f5_qfes_joint"][q][0]
        costs.append([target, *row])
    def summary(x):
        a = np.abs(x)
        return dict(mean_abs=float(a.mean()), q50_q95_q99_max=np.percentile(a, [50, 95, 99, 100]).tolist(),
                    outside3=int((a > 3).sum()), exact=int((a == 0).sum()))
    t = np.array(costs)
    f5 = t[:, 1 + list(arms).index('f5_qfes_joint')]
    return dict(n=len(qids), f4_f5_exact_captions=same,
                methods={name:dict(vs_target=summary(col-t[:, 0]), vs_f5=summary(col-f5))
                         for name, col in zip(arms, t[:, 1:].T)})


if __name__ == "__main__":
    from uarcap_qfes.qfes_filter import load_vicuna_prompt_token_counter
    orig, folder, db, k, ids, voc, template = sys.argv[1:]
    if not Path(template).is_file() or k not in ("5", "7"):
        raise ValueError("require original template and k=5 or 7")
    qids = Path(ids).read_text(encoding="utf8").splitlines()
    if len(qids) != 2990:
        raise ValueError("require full IDs")
    source = {}
    def load(p):
        b = Path(p).read_bytes()
        source[Path(p).name] = hashlib.sha256(b).hexdigest()
        return json.loads(b, object_pairs_hook=unique)
    names = ['f1_whole_budget', 'f2a_random_span_seedA', 'f2b_random_span_seedB',
             'f3_consensus_only', 'f4_visual_only', 'f5_qfes_joint']
    arms = {name:load(Path(folder)/f"{db}__{name}__k{k}.json") for name in names}
    report = compare(load_vicuna_prompt_token_counter(voc, template), qids, load(orig), arms, int(k))
    print(json.dumps(dict(inputs=source, results=report), indent=2))
