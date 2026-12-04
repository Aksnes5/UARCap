# Reproducing the exact BN tokenizers on Windows

Tokenization in the Direction D preflight depends on **library versions as well as token
files**. BN used:

| Component | Version |
|---|---|
| Python | 3.11.0 |
| transformers | 5.17.0 |
| tokenizers | 0.23.2 |
| sentencepiece | 0.2.2 |
| mistral-common | 1.11.7 |

Loading call (identical in the audit):

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
n_tokens = len(tok.encode(text))
```

Special tokens are included exactly as produced by `encode`. The audit uses this count
for every prompt/evidence measurement.

## Vicuna-7B v1.3 (Track A, and Track B Video-LLaMA prompt accounting)

- Included here: `tokenizer_config.json`, `special_tokens_map.json`, `README.md`.
- **Not included:** `tokenizer.model` — LLaMA-1-derived non-commercial artifact.
- Acquire from the public source: `https://huggingface.co/lmsys/vicuna-7b-v1.3`
  (`tokenizer.model` only; do **not** download weights).
- Expected SHA-256 of `tokenizer.model`:
  `9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347` (499,723 B).
- Place it next to the included config files; `AutoTokenizer` then yields
  `LlamaTokenizer`, vocab 32,000, model_max_length 2,048.

## Mistral-Small-3.2-24B-Instruct-2506-FP8 (Track B)

- Included here: `tekken.json` (Mistral Tekken tokenizer, Apache-2.0), `params.json`,
  `README.md`.
- Expected SHA-256 of `tekken.json`:
  `6e2501687ccd0e1f30f36319eaf2b46958b897811e246cd8eb5d385b9e3de7d1` (19,399,895 B).
- Public source: `https://huggingface.co/RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8`
- In this environment `AutoTokenizer` loads the Tekken backend (vocab 131,072) and
  requires `mistral-common 1.11.7`.

## Qwen3.5-9B (Track B)

- Included here: `tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json`,
  `chat_template.jinja`, `LICENSE` (Apache-2.0).
- SHA-256 (from `TOKENIZER_FILE_INVENTORY.json`):
  - `vocab.json` `ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003`
  - `merges.txt` `a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d`
  - `tokenizer_config.json` `316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8`
  - `tokenizer.json` `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`
- Public source: `https://huggingface.co/Qwen/Qwen3.5-9B`
- Loads as `Qwen2Tokenizer`, vocab 248,044 (with added tokens: 248,077),
  model_max_length 262,144.

## Sanity check after assembly

For each directory, confirm class/vocab against `TOKENIZER_ENVIRONMENT.json`, then
re-run the local audit. On BN the sample encoding of `"a person is riding a bike"` was:

- Vicuna: `[1, 263, 2022, 338, 364, 4821, 263, 4768, 446]`
- Mistral: `[1097, 2965, 1395, 42817, 1261, 41546]`
- Qwen3.5-9B: `[64, 1637, 369, 19232, 264, 12591]`

If these differ, the tokenizer or library version does not match the BN audit.
