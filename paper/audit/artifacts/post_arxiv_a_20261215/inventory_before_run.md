# Post-submission Priority-A inventory (before long runs)

Date (UTC): 2026-12-15
Branch: `post-arxiv-a-20261215`
Base commit: `d63e2b2` (`phd-2027`, clean before branch creation)

Frozen inputs (read-only for this work): `paper/manuscript/main.tex`, checked-in
PDF, `paper/audit/provenance.tsv`, `paper/audit/artifacts/*` (existing files),
`eval_output/phase3_impact/results.json`, shipped DT checkpoint
`models/aemo/dt/aemo_dt_sdp_jtsoc_v2cal.pt` (SHA-256
`73fe14bd111b1620b4784c7f05919c499261cbda0365ede8a815f7672981e09f`), and
PPO retrain checkpoints `models/aemo_sb3/ppo_retrain_20261125/tuned_seed{0,1,2}_4003k.zip`.

| Item | State | Evidence / gap |
|---|---|---|
| 2.1 / Q2 Full-FCAS expanded surface | **Implemented already; plan note stale; missing same-checkpoint multi_market comparison** | `configs/aemo_autoresearch_evaluator.sdp_teacher_expanded_full.json` already sets `action_mode="full_fcas"`; shipped DT output `eval_output/physics_v2/expanded_full_v2cal` and three tuned-PPO outputs `eval_output/ppo_retrain_20261125/expanded_full/tuned_seed{0,1,2}` have 9-D action logs and the 30-scenario manifest. The plan's “current expanded uses 3-dim multi_market” note is stale (that applies to the older 27-scenario `expanded_rtg10.json` config with the old 204.8k PPO and constant RTG=10). A fresh same-checkpoint, same-manifest `multi_market` run is needed to isolate the action-protocol effect. |
| 3.1 Impact-aware J_t(soc) validation | **Mechanism implemented; sign fixed; existing v2cal sign check has 18 cells but lacks over-trading metrics / teacher-upper-bound comparison in one artifact** | `compute_cost_to_go_table` reprices stage costs through `env._impact`; `AEMOAgent._init_jtsoc_table` passes it. Existing `eval_output/phase3_impact/jtsoc_sign_verification_v2cal.json` shows j_t_soc $1.624M vs constant-rtg0.0 $1.915M across 9 cells (constant wins 7/9). We will re-run both modes with throughput/EFC/over-trading metrics and compare against Oracle upper-bound evidence. |
| 3.2 / Q5 Fallback RTG sweep | **Runnable; existing canonical sweep is 0/5/10/20/50 against old PPO and no near-zero sweep** | `phase3_impact_eval.py` hard-codes canonical output and lacks per-cell throughput metrics; canonical results contain old-context rtg sweep. Need fresh justifiable near-zero constant sweep with same checkpoints, stats and in-sample vs OOS distinction. |
| 3.4 Fixed vs decaying RTG | **Partial: decaying update implemented; explicit fixed prompt option missing** | `AEMOAgent` historically updates scalar prompt with `stable_rtg_update` (`rtg_update_mode="reward_decay"` after this branch). Added explicit `rtg_update_mode="fixed"` plus evaluator plumbing and regression tests. Will compare on the 9-cell impact surface (and expanded if feasible). |
| 3.3 Oracle_MI numerical diagnosis | **Broken numerically; now diagnosed/fixed with convergence diagnostics + tests** | Legacy `solve_mi` updated prices from already-impacted prices each iteration (accumulating energy deltas and multiplying FCAS attenuation), updated only on a weak profit tolerance, never reported convergence, and evaluated the ceiling with linearization prices inconsistent with its own dispatch. Torrens SA1 Oct legacy iterations: $2.47M -> $5.41M -> $4.59M -> $5.43M -> $5.18M (2.10× PT); supply curves have only 3–4 fuel-tier points per interval with large steps, so large-battery best response can oscillate. Corrected direct-map solve now anchors to base prices, reports price residual/convergence/iterations/clipping, and tests cover sign/monotonicity/oscillation. Ceiling remains untrusted unless converged. |
| Q3 / 5.1 Artifact provenance | **Missing script; added `scripts/log_artifact.py` + tests** | Records SHA-256, sizes, git commit/branch/dirty state, runtime, configs (small JSON embedded), inputs, seeds, commands, timestamps; external paths sanitized. Will be used for every post-arXiv output manifest. |
