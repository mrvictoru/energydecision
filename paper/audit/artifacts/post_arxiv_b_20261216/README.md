# Post-submission Priority-B evidence: extra tuned PPO seeds 3 and 4 (2026-12-16)

Scope: post-submission evidence for the first open question in the frozen
preprint — whether the DT-vs-PPO seed-mean ordering persists when tuned PPO
seeds are expanded from three (`tuned_seed0..2`) to five (`tuned_seed0..4`).
No manuscript, checked-in PDF, `paper/audit/provenance.tsv`, canonical
artifact JSON/CSV/TSV, or `eval_output/ppo_retrain_20261125/` file was modified.
All new outputs are under new paths; this branch is the PR #38 branch
`post-arxiv-a-20261215` (base `phd-2027`, working tree started from
`48cfbc1`); this evidence was committed and pushed on that branch.

## 1. Pre-flight protocol confirmation

- Protocol: `paper/audit/ppo_retrain_20261125.md`.
- Selected Optuna trial 6 config
  `models/aemo_sb3/ppo_retrain_20261125/optuna/best_params.json`, SHA-256
  `66e7f46b8851c1d69d4426a00301a60a8e29888fe33a5a26b17564c7f9f32153`:
  `learning_rate=9.198e-4`, `gamma=0.97607`, `clip_range=0.21809`,
  `ent_coef=3.271e-7`, `vf_coef=0.46763`, `n_steps=512`, `net_arch=[400,300]`,
  with `n_envs=20`, `batch_size=64`, `n_epochs=10`, device CPU for MLP PPO.
- Existing tuned checkpoints `tuned_seed0/1/2_4003k.zip` metadata confirmed
  matching that config (4,003,840 steps). SHA-256 verified against
  `paper/audit/artifacts/ppo_retrain_20261125.json`:
  - seed0 `bf0d9cb284a50d562afa2f79736ec29b6a343c50ea2aedaa0ae1dda4c93094bf`
  - seed1 `a76f0150a61c65f1ab82c61092ecf25cbe0ab7cac407a6d91e24391ff2f043fa`
  - seed2 `24565c9abd40242775e1c8be0a1eabce5bbf8809adcd134e4ca0ef4f846e45cb`
- Canonical `data_split_manifest.json` SHA-256
  `bdfaf14e096b8832e6e82dd18f557a9203dbd73cf532b15f1465ca56c8408f73`
  was preserved; the new run-dir manifest has identical data/split/window
  content and differs only in regeneration metadata (timestamp/git state).
- Seeds 3 and 4 did not already exist. Distrobox `energydecision-gpu`
  versions: Python 3.10.12, SB3 2.8.0, polars 1.41.0, numpy 2.2.6,
  scipy 1.15.3, optuna 4.8.0, torch 2.9.0+cu130. `statsmodels` is not installed.
- Reference numbers verified directly from canonical JSON (DT means
  16,501 / 33,791 / 29,124 / 30,791; PPO 3-seed means 9,708 / 28,070 /
  17,214 / 19,212; impact 212,791 vs 133,056 and seed ratios 2.26 / 0.91 /
  2.96; impact 3-seed aggregate/win/CI reproduced with 0.0 diff).

### Canonical evaluation seeds 0-2 reused (not re-run)

The new e2e run root `eval_output/post_arxiv_b_20261216/` contains copies of
the frozen canonical evaluation outputs for seeds 0-2. Seeds 3/4 were newly
evaluated on all four identity surfaces in the same run root. The pre-specified
primary checkpoint remains `tuned_seed0` (median validation of the original
three seeds); `run_evaluations.py` was invoked with `--primary-tag tuned_seed0`
so the primary was not re-selected over five seeds.

### Data-mirror normalization note (reproducible overlay)

The canonical dispatch surface ran last with `fit_global_stats=true` and
rewrote the six SA1 2024 processed files in
`data/aemo_eval_mirror_20261125/` with dispatch-only normalization. New
seeds on standard/expanded/fresh therefore cannot read those mutated SA1 files
without changing the data distribution relative to seeds 0-2. The original
mirror was left untouched. `scripts/post_arxiv_b_prepare_overlay.py` built a
new overlay `eval_output/post_arxiv_b_20261216/data_cache_standard_overlay/`
with symlinks for all other mirror entries and reconstructed pre-dispatch
standard-normalized SA1 files. Validation (`overlay_validation.json`) compared
all 17 time/market observation features over all 1,728 steps of all six SA1
scenarios against canonical seed-0 rollout observations: max absolute
difference `2.97e-8`–`4.30e-8` (float32 rounding). Raw inputs differ only by
`<=5e-13` float retrieval noise; the full-row cache hash differs because it
hashes raw float rows, but policy observations are identical at float32
precision. Dispatch new-seed runs read the original mirror (current dispatch
state); the overlay is used for standard/expanded/fresh.

## 2. Training seeds 3 and 4

Exact frozen protocol command was run for seeds 3 and 4 (4,003,840 actual
steps each, milestones 250k/500k/1M/2M/4M, CPU, n_envs=20, same data split and
config). Both trained cleanly once; no re-runs or failures.

| Seed | Checkpoint | Checkpoint SHA-256 | Meta SHA-256 | Wall (h) | Validation mean profit ($/ep) |
|---:|---|---|---|---:|---:|
| 3 | `models/aemo_sb3/ppo_retrain_b_20261216/tuned_seed3_4003k.zip` | `7bee63001d2ab4379411183f05f7368add6a777f724ebcf7dc1ea28d2cb90681` | `0b4f9c64b1dfe18e4955505229287cff42b48aee06432409f64e07611fb9c736` | 0.80 | 42,908.55 |
| 4 | `models/aemo_sb3/ppo_retrain_b_20261216/tuned_seed4_4003k.zip` | `c7209b71cc993cb11f9e6962b73baeb7e10b6669d9a817327bbfd1c216a65aed` | `a11403426792deeed58d6cae9a5100c8d272e34013bb6f45f0ab0ba5cebe6c7d` | 0.77 | 43,651.28 |

Runtime estimate before the long job was ~1.5–1.6 h per seed based on
canonical runs under load; actual unloaded runtime was ~0.77–0.80 h per seed.
Both checkpoints report `num_timesteps=4,003,840`, `seed=3/4`,
`n_steps=512`, `batch_size=64`, `n_epochs=10`, `gamma=0.976066`,
`learning_rate=9.19777e-4`, `policy_kwargs={"net_arch":[400,300]}`.

## 3. Pre-registration and method

`pre_registration.md` was written before any seeds-3/4 identity or impact
outcome was inspected. Analysis (`scripts/post_arxiv_b_analyze.py`) follows P4:
within-cell mean PPO across the five seeds; 10,000-resample percentile
bootstrap (seed 42); paired DT−PPO cell differences; per-seed ratios/wins
reported for all five. The sanity check first reproduced the canonical
3-seed aggregate and impact values exactly (max absolute difference `0.0` for
every surface and impact) before adding seeds 3/4 to the mean.

Hierarchical model per surface (and impact): `d[s,c] = μ + u_seed[s] +
v_cell[c] + ε[s,c]`, REML fitted with a scipy/numpy restricted log-likelihood
implementation (multi-start L-BFGS-B profiled variance components, GLS μ and
SE), because `statsmodels` is unavailable. Reported new-seed prediction
interval is **seed-variance-aware**, for a new seed's surface-average
difference over the same C cells:
`μ ± 1.96 × sqrt(SE_μ² + σ_seed² + (σ_cell² + σ_ε²)/C)`. Conditional
cell-bootstrap intervals are kept separate and labelled conditional on the
five observed seeds.

## 4. Five-seed results

Display values rounded; unrounded values are in `results.json`.

### Identity surfaces

| Surface | n | DT $/ep | PPO 5-seed mean | DT/PPO | Δ (DT−PPO) | 95% cell-bootstrap CI | DT cell wins | Seeds exceeding DT |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Standard 2024 | 30 | 16,501 | 9,951 | 1.658 | +6,551 | [4,788, 8,480] | 27/30 | 0/5 |
| Dispatch-matched | 12 | 33,791 | 30,087 | 1.123 | +3,703 | [−5,660, 10,482] | 10/12 | 2/5 |
| Expanded broad-2024 | 30 | 29,124 | 18,877 | 1.543 | +10,247 | [5,568, 18,049] | 27/30 | 2/5 |
| 2025 OOD | 6 | 30,791 | 21,393 | 1.439 | +9,398 | [2,029, 19,962] | 5/6 | 1/5 |

Three of four conditional cell-bootstrap CIs exclude zero (standard, expanded,
2025 OOD); dispatch-matched includes zero.

Per-seed surface means and DT/PPO ratios (all five seeds):

| Surface | seed0 | seed1 | seed2 | seed3 | seed4 |
|---|---:|---:|---:|---:|---:|
| Standard $/ep (ratio) | 8,836 (1.868) | 14,180 (1.164) | 6,109 (2.701) | 12,231 (1.349) | 8,398 (1.965) |
| Dispatch $/ep (ratio) | 28,114 (1.202) | 36,778 (0.919) | 19,318 (1.749) | 41,087 (0.822) | 25,140 (1.344) |
| Expanded $/ep (ratio) | 13,736 (2.120) | 31,850 (0.914) | 6,057 (4.809) | 31,735 (0.918) | 11,010 (2.645) |
| 2025 OOD $/ep (ratio) | 14,922 (2.063) | 34,802 (0.885) | 7,912 (3.892) | 30,098 (1.023) | 19,230 (1.601) |
| Cell wins (std/disp/exp/2025) | 29,10,29,5 | 25,9,20,2 | 30,12,30,6 | 27,8,25,4 | 28,11,29,6 |

Reversals (seed mean profit > DT mean): **seed1** on dispatch (0.919),
expanded (0.914), 2025 OOD (0.885); **seed3** on dispatch (0.822) and expanded
(0.918). Seed3 is a near-tie on 2025 OOD but still below DT (ratio 1.023);
seed4 is below DT on all four surfaces. Counts: standard 0/5, dispatch 2/5,
expanded 2/5, 2025 OOD 1/5; total 5 seed-surface reversals across two seeds
(seed1 and seed3).

### Nine-cell market-impact stress test (piecewise merit order)

| Metric | Value |
|---|---:|
| DT mean $/ep | 212,791 |
| PPO 5-seed mean $/ep | 111,358 |
| DT/PPO ratio of means | 1.911 |
| Paired Δ (DT−PPO) | +$101,433 |
| 95% cell-bootstrap CI | [$51,855, $155,044] |
| DT cells won vs 5-seed mean | 9/9 |
| Per-battery ratios (small / Hornsdale / Torrens) | 1.893 / 1.840 / 1.976 |

Per-seed impact results: ratios **2.260, 0.913, 2.961, 3.489, 2.202**; DT cell
wins **9/9, 7/9, 9/9, 9/9, 9/9** for seeds 0..4. Seed1 still reverses the mean
(0.913, 7/9 cells); seeds 3 and 4 are strongly favorable (3.489 and 2.202).
The 5-seed impact CI excludes zero. This improves the aggregate ratio relative
to the 3-seed 1.60× because new seeds 3/4 are strong under the impact model;
the seed-specific spread is now 0.91–3.49×, wider than before.

## 5. Hierarchical REML model (seed-variance-aware)

All fits used the five seeds × cells per surface; optimizer reported
convergence to relative function reduction for every surface and impact.

| Surface | μ̂ (DT−PPO) | 95% CI on μ | σ_seed² / σ_seed | σ_cell² / σ_cell | σ_ε² / σ_ε | New-seed pred. interval (seed-variance-aware) | Conditional cell-bootstrap CI |
|---|---:|---|---:|---:|---:|---|---|
| Standard 2024 | +6,551 | [3,273, 9,828] | 9.44e6 / 3,072 | 2.17e7 / 4,654 | 2.80e7 / 5,293 | [−755, 13,856] | [4,788, 8,480] |
| Dispatch-matched | +3,703 | [−6,945, 14,352] | 5.11e7 / 7,150 | 1.68e8 / 12,967 | 3.17e8 / 17,801 | [−17,862, 25,268] | [−5,660, 10,482] |
| Expanded broad-2024 | +10,247 | [−1,269, 21,763] | 1.14e8 / 10,699 | 1.56e8 / 12,501 | 9.63e8 / 31,032 | [−16,506, 37,000] | [5,568, 18,049] |
| 2025 OOD | +9,398 | [−3,627, 22,424] | 8.18e7 / 9,042 | 1.20e8 / 10,947 | 2.35e8 / 15,337 | [−17,268, 36,065] | [2,029, 19,962] |
| Impact 9-cell | +101,433 | [25,022, 177,844] | 3.80e9 / 61,641 | 4.93e9 / 70,216 | 9.55e9 / 97,701 | [−61,705, 264,571] | [51,855, 155,044] |

Interpretation: the fixed-effect mean is positive on all surfaces and
positive with CI excluding zero for standard and impact; for dispatch,
expanded, and 2025 OOD the HLM μ CI includes zero. The seed variance component
is large everywhere; the new-seed prediction interval includes negative values
on every surface (including impact), so the 5-seed mean ordering should not be
read as a population guarantee about a new PPO seed. The seed-variance-aware
interval is much wider than the conditional cell-bootstrap interval, as
expected: the latter resamples cells conditional on the five observed seeds.

## 6. Verdict

- **Does the seed-mean ordering persist?** Yes on the 5-seed within-cell mean
  for all four identity surfaces and for the impact mean: DT remains above PPO
  everywhere (ratios 1.658 / 1.123 / 1.543 / 1.439; impact 1.911). However the
  advantage attenuates on standard (1.70→1.66), dispatch (1.20→1.12), expanded
  (1.69→1.54), and 2025 OOD (1.60→1.44). Three of four conditional CIs exclude
  zero; dispatch includes zero. The joint hierarchical model is positive but
  its μ CI includes zero for dispatch, expanded and 2025 OOD, and all
  new-seed prediction intervals include zero/negative differences.
- **Which seeds reverse?** seed1 on dispatch, expanded, 2025 OOD and impact
  (impact 7/9 cells); seed3 on dispatch and expanded (and a near-tie 1.023 on
  2025 OOD, still DT-favouring). The ordering is not seed-robust; expanding to
  five seeds increases the number of reversing seeds from one to two even
  though the seed-mean ordering survives.
- **Impact:** the 5-seed impact mean ratio is 1.911× with 9/9 mean-cell wins
  and a CI excluding zero, but seed1 still reverses (0.913, 7/9), and the
  seed-specific range 0.91–3.49× is wider than the 3-seed 0.91–2.96×. Impact
  remains a seed-sensitive stress test, not a universal win.
- **n=5 caveat:** five seeds still cannot characterise the full seed
  distribution; no population-robustness claim is made.

## 7. Effect on the frozen manuscript / v2 recommendation

If the manuscript were revised to a v2 using five seeds, Table 1 changes in
every PPO row (DT unchanged):

| Surface | Current Table 1 (3-seed) | 5-seed replacement |
|---|---|---|
| Standard 2024 | PPO 9,708; Δ +6,793 [4,996, 8,695]; 1.70× | PPO 9,951; Δ +6,551 [4,788, 8,480]; 1.66× |
| Dispatch-matched | PPO 28,070; Δ +5,721 [−1,769, 10,999]; 1.20× | PPO 30,087; Δ +3,703 [−5,660, 10,482]; 1.12× |
| Expanded broad-2024 | PPO 17,214; Δ +11,910 [6,787, 20,435]; 1.69× | PPO 18,877; Δ +10,247 [5,568, 18,049]; 1.54× |
| 2025 OOD | PPO 19,212; Δ +11,579 [3,776, 24,888]; 1.60× | PPO 21,393; Δ +9,398 [2,029, 19,962]; 1.44× |

Section 6 impact numbers also change: 3-seed PPO mean 133,056, ratio 1.60×,
Δ +79,736 [29,842, 132,933], 8/9 wins, per-battery 1.81/1.53/1.63, seed ratios
2.26/0.91/2.96, seed win counts 9/7/9 → 5-seed PPO mean 111,358, ratio 1.91×,
Δ +101,433 [51,855, 155,044], 9/9 mean-cell wins, per-battery
1.89/1.84/1.98, seed ratios 2.26/0.91/2.96/3.49/2.20, seed win counts
9/7/9/9/9. Captions/abstract/conclusion text that says "three seeds", "one of
three PPO seeds reverses three surface means", and "seed-specific ratio spans
0.91–2.96×" would need updating to five seeds / two seeds reversing at least
one surface / span 0.91–3.49×, and the hierarchical seed-variance interval
should be reported alongside the conditional cell-bootstrap CI.

**Recommendation:** prepare a v2 (not leave v1 as final if the revision window
is available), because five seeds change every PPO row in Table 1 and Section 6
and supply the requested hierarchical seed-variance test. The v2 should retain
the honest caveat that n=5 is not a population guarantee: the seed-mean
ordering persists, but the advantage is smaller and seed reversals persist
(seed1 and seed3 on identity surfaces; seed1 on impact). A separate follow-up
paper is appropriate only if a larger seed study (e.g. many more seeds plus
full hierarchical covariance/tail analysis) is planned; leaving v1 unchanged is
defensible only as explicitly conditional on three seeds, with the new evidence
cited as a follow-up/post-submission audit.

## 8. Artifacts and reproduction

All commands are listed in `run_commands.txt`. Key files in this directory:

- `pre_registration.md` — frozen analysis specification written before new outcomes.
- `results.json` — unrounded per-seed/per-cell values, 5-seed aggregates, CIs, impact, hierarchical fits.
- `surface_seed_means.csv`, `surface_cells.csv`, `impact_seed_summary.csv`, `impact_cells.csv` — compact tables.
- `manifest.json` — provenance produced by `scripts/log_artifact.py` (hashes, configs, seeds, commands, timestamps).
- `overlay_validation.json`, `standard_global_stats.json` — data-overlay validation and standard global stats.
- Large rollout/evaluation outputs remain under `eval_output/post_arxiv_b_20261216/` and new checkpoints under `models/aemo_sb3/ppo_retrain_b_20261216/` (both ignored/private, not moved or overwritten from canonical paths).

New code/scripts added for this work: `scripts/post_arxiv_b_prepare_overlay.py`,
`scripts/post_arxiv_b_analyze.py`; `scripts/ppo_retrain_run_evaluations.py`
gained backward-compatible `--primary-tag` and `--surfaces` flags. Frozen
inputs were read-only throughout.

## 9. Caveats / deviations

1. Work was performed on the PR #38 branch `post-arxiv-a-20261215` per user
   instruction instead of creating a separate `post-arxiv-b-20261216` branch.
2. Standard/expanded/fresh new-seed evaluation used the reconstructed
   pre-dispatch SA1 overlay described above rather than the evolved canonical
   mirror state; the original mirror was untouched and overlay features were
   validated against canonical observations.
3. `statsmodels` is not installed in the distrobox, so the hierarchical model
   uses the documented scipy/numpy REML implementation; it was unit-checked on
   synthetic balanced data and converged on all real fits.
4. Seeds 0-2 were not retrained or re-evaluated; canonical seed 0-2 evaluation
   outputs were copied into the new eval root and reused, and the 3-seed
   aggregate was reproduced exactly (`0.0` max diff) before adding seeds 3/4.
5. Expanded and 2025 OOD random starts are not paired draw-for-draw across
   policies (pre-existing evaluator behaviour); cell CIs condition on observed
   seeds and cells, not on independent seed draws.
6. The impact new-seed runs wrote PPO-only result files under
   `eval_output/post_arxiv_b_20261216/impact/`; the DT cells were taken from the
   frozen canonical impact results and verified identical.
7. Five seeds still bound only five checkpoints; the hierarchical seed
   variance estimate and new-seed interval are themselves uncertain with n=5.
