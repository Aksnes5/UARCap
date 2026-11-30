# UARCap Q2 V3 — Windows laptop handoff

**Status:** `UARCAP_RAW_ASSETS_LAPTOP_HANDOFF_READY`
**Final V3 experiment commit:** `b81d170f5a0b1626a075d8f617e8898e152f67c6`
**Handoff branch:** `antigravity/uarcap-q2-final-paper-handoff`
**Repository:** https://github.com/Aksnes5/UARCap

This handoff is for independent scientific review, code review, CPU recomputation,
figure/table work, and paper writing on a Windows laptop. It is **not** a GPU
reproduction package. Do not download or run model weights on the laptop.

## 1. Clone the handoff branch

```powershell
git clone --branch antigravity/uarcap-q2-final-paper-handoff `
  https://github.com/Aksnes5/UARCap.git UARCap_handoff
cd UARCap_handoff
```

Do not clone into and overwrite an existing dirty Windows worktree. Use a new
directory. The branch retains V3, V2, and v0.8 history.

## 2. Large files

The branch contains split, lossless archives:

- `paper_handoff/17_INTEGRITY_MANIFESTS/assets_parts/`
  `UARCAP_RESEARCH_ASSETS_20261130.tar.gz.part-00` and `.part-01`
- `paper_handoff/01_RAW_CONVERSATIONS/raw_public.tar.gz.part-*`
  (raw sessions; all files except the secret-bearing c357 session)
- `paper_handoff/01_RAW_CONVERSATIONS/c357_full.tar.gz.enc`
  (encrypted complete c357 session; **key is not uploaded**)
- `paper_handoff/01_RAW_CONVERSATIONS/c357_redacted.tar.gz`
  (reviewable derivative of c357 with credential values replaced)

Reassemble a split archive (PowerShell):

```powershell
function Join-Parts($pattern, $out) {
  $files = Get-ChildItem $pattern | Sort-Object Name
  $fs = [IO.File]::Create($out)
  foreach ($f in $files) {
    $in = [IO.File]::OpenRead($f.FullName)
    $in.CopyTo($fs)
    $in.Close()
  }
  $fs.Close()
}
Join-Parts "paper_handoff\17_INTEGRITY_MANIFESTS\assets_parts\UARCAP_RESEARCH_ASSETS_20261130.tar.gz.part-*" "assets.tar.gz"
Join-Parts "paper_handoff\01_RAW_CONVERSATIONS\raw_public.tar.gz.part-*" "raw_public.tar.gz"
```

Then:

```powershell
tar -xzf assets.tar.gz
tar -xzf raw_public.tar.gz
tar -xzf paper_handoff\01_RAW_CONVERSATIONS\c357_redacted.tar.gz
```

The asset archive extracts a `home/bn/...` tree. The raw-session archive extracts
the Claude project/session tree plus the repo historical chat logs.

## 3. Encrypted full c357 session

The complete raw c357 JSONL contains a historical settings dump with an
`ANTHROPIC_AUTH_TOKEN`. It is intentionally **not** published in plaintext.
`c357_redacted.tar.gz` is safe for review and preserves all non-secret structure.
The encrypted full archive can be decrypted only with the key held separately on
the server at:

`/home/bn/uarcap_q2_runtime/v3/HANDOFF_RAW_KEY_DO_NOT_UPLOAD.txt`

The key is not in this repository or archive. Transfer it only through an
authorized secure channel. Do not commit it to GitHub.

Decrypt in Git Bash/WSL/OpenSSL:

```bash
openssl enc -d -aes-256-cbc -md sha256 \
  -in c357_full.tar.gz.enc -out c357_full.tar.gz \
  -pass file:/secure/path/HANDOFF_RAW_KEY_DO_NOT_UPLOAD.txt
tar -xzf c357_full.tar.gz
```

## 4. Integrity checks

Run from the handoff root:

```powershell
Get-FileHash -Algorithm SHA256 `
  paper_handoff\17_INTEGRITY_MANIFESTS\assets_parts\* |
  Format-Table -AutoSize
```

Compare against:

- `paper_handoff/17_INTEGRITY_MANIFESTS/HANDOFF_FILE_MANIFEST.json`
- `paper_handoff/17_INTEGRITY_MANIFESTS/SHA256SUMS.txt`
- `paper_handoff/17_INTEGRITY_MANIFESTS/ASSET_TREE_MANIFEST.json`
- `paper_handoff/01_RAW_CONVERSATIONS/RAW_SESSION_EXPORT_MANIFEST.json`

The raw manifest records source and copied SHA-256 values; the archive manifest
records each selected asset's path, size, and SHA-256.

## 5. What the laptop should do

1. Read `16_LAPTOP_HANDOFF/LAPTOP_PENDING_SCIENTIFIC_AUDIT.md`.
2. Verify all hashes.
3. Review the paper against raw evaluator outputs and per-item rows.
4. Recompute CPU statistics and traditional metrics from existing predictions.
5. Review code and evidence-chain bugs; do not silently change raw data.
6. Produce fix proposals and, only if genuine re-inference is required, a separate
   server execution request for user authorization.
7. Do not load large models or run GPU inference.

## 6. Boundaries

- No new human annotation, adjudication, or video review.
- No V4, no new dataset, no new GPU inference.
- No model weights or video library are included.
- No credentials are included in plaintext archives.
- The final paper is not certified by this handoff; it is handed off for independent
  scientific audit.
