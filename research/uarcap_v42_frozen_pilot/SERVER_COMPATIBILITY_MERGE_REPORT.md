# UARCap V4.2 Server Compatibility Fixes Merge Report

- **Source Server Commit**: `db8c33ceca63a92b70da3f96d2db1eeb07320d01` (`research/uarcap_v42_server_cpu_preparation/SERVER_COMPATIBILITY_FIXES.diff`)
- **Verified Server Generator Freeze**: `configs/generator_config_freeze_server_verified.json` (SHA256 `9faaf6c8e089e193a592ab1f4627e72b6746537bb9a7146f25b5771922144524`, `original_production_v3_beam5`, `beam_width=5`, `decode_reserve_tokens=32`, `gpu_verified=false`)

## Merged Fixes (5/5 Applied & Tested)

| # | Fix Item | Files Updated | Verification |
|---:|---|---|---|
| 1 | **`models/mit.py` 64-char SHA256 correction** | `configs/server_asset_paths_from_handoff.json` | Corrected to exact 64-char `037b8b7576bbb2d0875470b9b7c7336e91b5494b5e81a3931c0bf6221cf89948` (`test_frozen_addendum_and_server_compat_configs`). |
| 2 | **`search.py` real production parameters (`max_len`, `end_of_sentences`)** | `src/uarcap_v42_pilot/server_backends.py` (`inspect_search_py_contract`) | Maps production `max_len=32` -> `entry_length=32` (`entry_length_source_field="max_len"`) and `end_of_sentences` -> `stop_token` / `stop_tokens_list` while preserving legacy `entry_length`/`stop_token` support (`test_search_py_contract_and_qformer_cache_resolver`). |
| 3 | **`SOURCE_SPLIT_MANIFEST` `splits_videos` schema compatibility** | `src/uarcap_v42_pilot/server_ops.py` (`op_prepare_isolation`, `op_build_cohort_chain`) | Supports both production `splits_videos` and legacy/unit-test `splits.<name>.videos` without breaking existing tests. |
| 4 | **Real EVCap production constructor & runtime compatibility** | `src/uarcap_v42_pilot/server_backends.py` (`RealServerEVCapGenerationBackend._ensure_loaded`) | Passes exact production `EVCap(...)` kwargs, handles working directory `ev_root`, transformers `4.46.0` `repo_type` compatibility patch, and DDP `module.` checkpoint prefix stripping. |
| 5 | **Server verified generator freeze & Q-Former cache paths** | `configs/generator_config_freeze_server_verified.json`, `configs/server_asset_paths_from_handoff.json`, `src/uarcap_v42_pilot/protocol.py` | Preserves fail-closed default `generator_freeze_candidate.json` while exposing `default_server_verified_generator_freeze_path()` for server validation after GPU equivalence check. |

## Non-Regression Check
- All 33 pre-existing math, data-isolation, model-interface, pilot-runner, and CLI closure tests plus 9 new PDQ/MIH/validation/compatibility tests passed (`42/42`).
- No frozen scientific parameters (`128+8` sources, `100K->500K`, `1,792` generations, `4h` clock, `42 GiB`, full-corpus exact Plackett-Luce gradient) were altered.
