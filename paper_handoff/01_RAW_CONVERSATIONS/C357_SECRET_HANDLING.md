# c357 session secret handling

One historical session, `c3570f0e-3884-45c8-a427-2cf10f49b003`, contains a
tool-output dump of `~/.claude/settings.json` including an `ANTHROPIC_AUTH_TOKEN`.
The raw original is preserved on the server and is **not published in plaintext**.

- `c357_full.tar.gz.enc` — complete raw c357 session, AES-256-CBC encrypted.
- `c357_redacted.tar.gz` — reviewable derivative with credential values replaced;
  JSON/JSONL structure is preserved, but this is not the raw original.
- Key: `/home/bn/uarcap_q2_runtime/v3/HANDOFF_RAW_KEY_DO_NOT_UPLOAD.txt`
  (mode 600; **not** in Git and **not** in the encrypted archive).
- Transfer the key only through an authorized secure channel. Do not commit it.

The remaining raw sessions contained no high-confidence credential pattern after
scanning; they are in `raw_public.tar.gz.part-*`.
