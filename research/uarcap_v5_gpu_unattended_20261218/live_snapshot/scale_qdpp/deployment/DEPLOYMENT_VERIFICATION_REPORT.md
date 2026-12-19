# Scale-QDPP Formal Queue Deployment Verification
- Branch / SHA: `antigravity/uarcap-scale-qdpp-formal-closure-20261220` / `c4a79e943273ac70d895d25d6f9b43458cf5cda4` (remote verified)
- Independent worktree: `/home/bn/videoufo_research/scale_qdpp_formal_workspace/repo`
- SHA256SUMS: 13/13 passed (SHA256SUMS.txt)
- Linux regression: 10 passed in 53.65s
- verify-math: rc=0, all_verified=True, protocol/arm/budget 1:1 parity=True
- audit-proxy-statistics: rc=0 under server venv; prior non-zero exit reproduced under anaconda3 py3.7 (no torch, rc=1) and /usr/bin/python3 (no numpy/scipy, rc=1); not a statistical failure.
- Real assets (actual server config `/home/bn/videoufo_research/scale_qdpp_formal_workspace/repo/research/uarcap_v42_frozen_pilot/configs/server_asset_paths_from_handoff.json`): all_exist=True; actual shared cache `/home/bn/videoufo_research/sc_vrr_runs_v1/shared_beam5_gen_cache`.
- server-preflight: blocked pending real S4 receipt `receipt_pdq_isolation_v2_1_pdqx.json`; queue runs fail-closed preflight with `--verify-e-row-mapping` once S4 completes.
- Q1 approved token: `/home/bn/videoufo_research/scale_qdpp_runs_v1/q1/auth_stage_q1.json` limits `{'max_wall_seconds': 3600.0, 'max_beam5_decodes': 3200, 'max_u_idf_passes': 0, 'max_backward_steps': 0, 'max_llm_backward_steps': 0, 'max_retriever_backward_steps': 2048, 'max_vram_gib': 42.0}`.
- Q2 conditional policy: `/home/bn/videoufo_research/scale_qdpp_runs_v1/q2/Q2_CONDITIONAL_AUTHORIZATION_POLICY.json`; unsigned template `/home/bn/videoufo_research/scale_qdpp_runs_v1/q2/auth_stage_q2_TEMPLATE_unsigned.json`; signed only after Q1 PASS + global budget.
- Q1/Q2 dependency: Q1 dev128 is a strict subset of Q2 dev256 (128/128 sources); Q1 train128 subset of Q2 train512. Q2 is selection-informed/exploratory, NOT independent confirmatory significance proof.
- Queue order: S4 -> V4.2 4h -> SC-VRR Phase1/Phase2 -> Scale-QDPP Q1 -> conditional Q2.

- Real asset SHA256 verification: all_hash_match=True (evcap checkpoint, production prompt, source split manifest, references.json, ids_train_split1683, q_train_split1683); shapes E=[1091712, 512], E_ids=1091712 match=True, q=[1683, 512], I=[1683, 196, 512].
