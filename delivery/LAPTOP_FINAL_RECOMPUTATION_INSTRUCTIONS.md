# Laptop final recomputation instructions

CPU-only. Do not load models or run inference.

## 1. Verify files

From the extracted supplement root:

```bash
sha256sum -c 05_INTEGRITY/SHA256SUMS.txt
```

## 2. Recompute P0 counts and unique keys

```bash
python3 - <<'PY'
import json, collections
from pathlib import Path
for p in sorted(Path('01_RAW_PREDICTIONS').glob('*/*.jsonl')):
    key_field = 'diagnostic' if 'text_' in p.name else 'condition'
    rows=[]; bad=0
    for line in p.open(errors='replace'):
        try: rows.append(json.loads(line))
        except Exception: bad += 1
    keys=[(r.get('item_id'), r.get(key_field)) for r in rows]
    print(p, 'rows', len(rows), 'unique', len(set(keys)), 'duplicates', len(keys)-len(set(keys)), 'bad_json', bad,
          'errors', sum(not r.get('ok') for r in rows),
          'parse_failures', sum(bool(r.get('ok')) and r.get('parsed_letter') is None for r in rows),
          'conditions', dict(collections.Counter(r.get(key_field) for r in rows)))
PY
```

Expected: Mistral/Qwen3.5-27B/Qwen3.5-9B each 9,077 formal + 4,239 text = 13,316;
total 39,948.

## 3. Recompute frozen-manifest evaluation (optional, CPU)

Use the supplied `04_SOURCE_CODE/scripts/eval_vidhalluc_clean.py`, frozen manifest
`02_RECEIPTS_CONFIGS/official/VIDHALLUC_CLEAN_MANIFEST.jsonl`, and the matching run
receipts. No GPU/vLLM is required for the evaluator. Example for Qwen3.5-9B:

```bash
python3 04_SOURCE_CODE/scripts/eval_vidhalluc_clean.py \
  --manifest 02_RECEIPTS_CONFIGS/official/VIDHALLUC_CLEAN_MANIFEST.jsonl \
  --predictions 01_RAW_PREDICTIONS/qwen35_9b/formal_predictions.jsonl \
  --predictions-receipt 02_RECEIPTS_CONFIGS/qwen35_9b/formal_run_receipt.json \
  --primary-model-id Qwen/Qwen3.5-9B \
  --expected-source-sha 9e5dc07752f74c3c5d7e35738dba09f0aa6dcbf5 \
  --text-only-predictions 01_RAW_PREDICTIONS/qwen35_9b/text_diagnostic_predictions.jsonl \
  --text-only-receipt 02_RECEIPTS_CONFIGS/qwen35_9b/text_run_receipt.json \
  --out-dir /tmp/p0_qwen35_9b_recompute --n-boot 2000 --n-perm 5000
```

For Mistral use model ID
`RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8`; for Qwen3.5-27B use
`Qwen/Qwen3.5-27B-FP8`. The Mistral text file contains one parse failure; keep it
and let the frozen denominator rule count it as incorrect.

## 4. Do not

- Do not infer missing rows.
- Do not edit raw JSONL.
- Do not substitute a different model/quantization.
- Do not publish the raw-session passphrase, if an encrypted session is present.
