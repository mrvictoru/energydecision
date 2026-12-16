# Post-submission Priority-A evidence (2026-12-15)

Scope: post-submission evidence for a possible arXiv v2 / follow-up paper.
No manuscript, checked-in PDF, `paper/audit/provenance.tsv`, or existing
canonical evidence artifact (JSON/CSV/TSV) was modified. On 2026-12-16 the
audit index README files and `docs/FUTURE_PLAN.md` were updated only to link
this post-submission directory and record its outcomes. The submitted evidence
under `paper/audit/artifacts/` and `eval_output/phase3_impact/` remains frozen.

- Branch: `post-arxiv-a-20261215` (base commit `d63e2b2`, `phd-2027`).
- Shipped DT: `models/aemo/dt/aemo_dt_sdp_jtsoc_v2cal.pt` (SHA-256
  `73fe14bd111b1620b4784c7f05919c499261cbda0365ede8a815f7672981e09f`),
  sidecar `return_scale = 23284.83`.
- Corrected PPO checkpoints: `models/aemo_sb3/ppo_retrain_20261125/tuned_seed{0,1,2}_4003k.zip`.
- Impact/upper-bound scenarios: 3 scenarios × 3 batteries × 3,744 five-minute
  steps, `action_mode="full_fcas"` (9-D), `piecewise_merit_order` impact at
  intensity 1.0, `real_world` LFP degradation at 30 °C, fixed start.
- No retraining, no raw checkpoint relocation, and no canonical file writes.

## 1. Inventory before long runs

Detailed pre-run inventory: `inventory_before_run.md`.

| Item | Status | Finding |
|---|---|---|
| 2.1 / Q2 Full-FCAS expanded surface | **Already implemented in canonical config; stale plan note; missing same-checkpoint multi_market counterfactual** | `configs/aemo_autoresearch_evaluator.sdp_teacher_expanded_full.json` already sets `action_mode="full_fcas"` (9-D), 30 scenarios × 5 episodes, 288 h, 10 MWh/5 MW. Existing shipped DT `eval_output/physics_v2/expanded_full_v2cal` and 3 tuned PPO outputs `eval_output/ppo_retrain_20261125/expanded_full/tuned_seed{0,1,2}` are 9-D. The `FUTURE_PLAN` note that expanded uses 3-D `multi_market` is stale; the older 27-scenario `expanded_rtg10.json` config used legacy PPO and constant RTG=10. Fresh PPO multi_market runs plus exact counterfactual DT/PPO re-pricing were added. |
| 3.1 Impact-aware J_t(soc) validation | **Implemented/runnable; validated** | `compute_cost_to_go_table` reprices actions through `env._impact`; sign convention was already fixed. Fresh nine-cell j_t_soc vs constant-rtg0.0 run reproduces canonical sums exactly and adds over-trading metrics. |
| 3.2 / Q5 Fallback RTG sweep | **Implemented/runnable** | Fresh near-zero sweep `{-5, 0, 5}` on the nine-cell impact surface, with per-battery/per-cell profit, degradation, EFC and in-sample vs LOSO selection separation. |
| 3.3 Oracle_MI numerical diagnosis | **Broken numerically; diagnosed and code fixed with convergence diagnostics + regression tests** | Legacy loop accumulated impacts from already-impacted prices, updated FCAS attenuation multiplicatively, and had only a weak profit-change check with no convergence flag. Even after direct base-anchored fixed-point mapping, all 9 cells remain non-convergent (coarse 4-point supply curves with $699–$984/MWh tier gaps). Ceiling is not trustworthy. |
| 3.4 Fixed vs decaying RTG | **Partial before; fixed-prompt option added and tested** | Added explicit `rtg_update_mode="fixed"` alongside historical `stable_rtg_update` (`reward_decay`) in `AEMOAgent` and evaluator plumbing. Full nine-cell impact comparison at RTG=0.0 completed. |
| Q3 / 5.1 Artifact provenance | **Added** | `scripts/log_artifact.py` records SHA-256/size, git commit/branch/dirty state, runtime, configs, inputs, seeds, commands, timestamps; external paths sanitized. Tests added. |

## 2. Key results

All means below are unrounded in the JSON; rounded display values are also
reported in `results.json`. Paired CIs are 10,000-resample percentile
bootstraps of cell-level differences (seed 42). PPO seed spread is conditional
on the three observed checkpoints, not a population interval.

### 2.1 Expanded broad-2024: full_fcas vs multi_market

Protocol: 30 scenarios (5 regions × 6 two-week windows) × 5 random-start
episodes × 3,456 five-minute steps, medium battery 10 MWh / 5 MW, 288 h per
episode, deterministic DT (`rtg_mode="j_t_soc"`), three tuned 4M-step PPO
seeds. `full_fcas` uses the 9-D action envelope; `multi_market` uses the legacy
3-D envelope (only energy, RAISEREG, LOWERREG consumed; the 9-D-trained
checkpoints have their leading 3 dimensions consumed). For the legacy-DT leg,
the deterministic j_t_soc trajectory is action-mode invariant (same observed
state/action/SOC sequence), so multi_market metrics were obtained by exact
counterfactual re-pricing of the frozen full_fcas trajectories. The fresh
1-episode multi_market DT rollout validated this: profit difference
`$2.55e-5` per episode (relative `1.93e-9`), with identical actions/observations.
Fresh multi_market PPO runs were executed in the real 3-D environment.

| Protocol | DT mean ($/ep) | PPO 3-seed mean ($/ep) | DT/PPO | Paired Δ (DT−PPO) | 95% CI | Cell wins |
|---|---:|---:|---:|---:|---|---:|
| full_fcas (canonical, reused + checked) | 29,124.327433 (29,124) | 17,213.991358 (17,214) | 1.692 | +11,910.336075 | [6,787.368, 20,434.742] | 29/30 |
| multi_market (fresh PPO + exact DT counterfactual) | 29,208.504827 (29,209) | 16,803.659277 (16,804) | 1.738 | +12,404.845550 | [7,676.668, 20,545.012] | 30/30 |
| multi_market paired counterfactual | 29,208.504827 (29,209) | 16,815.007102 (16,815) | 1.737 | +12,393.497725 | [7,596.608, 20,621.374] | 30/30 |

Per-PPO-seed ordering (full_fcas → fresh multi_market):

| Seed | full_fcas PPO ($/ep) | full_fcas ratio / wins | multi_market PPO ($/ep) | multi_market ratio / wins |
|---|---:|---|---:|---|
| tuned_seed0 | 13,735.595112 | 2.120 / 29/30 | 11,952.227395 | 2.444 / 30/30 |
| tuned_seed1 | 31,849.844111 | 0.914 / 20/30 | 32,292.808330 | 0.904 / 21/30 |
| tuned_seed2 | 6,056.534851 | 4.809 / 30/30 | 6,165.942106 | 4.737 / 30/30 |

**Verdict:** Full-FCAS harmonisation did not change the ordering. DT leads the
PPO three-seed mean under both protocols (1.69× full_fcas, 1.74× multi_market),
but PPO seed 1 still exceeds the DT mean under both (0.91×), and dispatch/OOD
seed-sensitivity caveats in the manuscript remain. The historical
`expanded_rtg10` 27-scenario multi_market artifact used a different baseline
and is not a same-checkpoint protocol comparator.

### 3.1 Impact-aware j_t_soc vs shipped constant rtg0.0 fallback

Nine-cell impact surface; `j_t_soc` sum `$1,623,996.934` / mean
`$180,444.104` (180,444 rounded) vs constant `rtg0.0` (`reward_decay`)
sum `$1,915,122.579` / mean `$212,791.398` (212,791 rounded), ratio 0.848,
paired Δ = `-$32,347.294` [95% CI `-$85,250.721`, `+$12,336.726`], DT wins
2/9 cells (hornsdale SA1-Oct and torrens SA1-Oct only), Wilcoxon p=0.301.
By battery: small Δ `-$4,075.800` (CI `-$6,662.102`, `-$487.008`), 0/3 wins;
hornsdale `-$28,220.208` (CI `-$139,563.489`, `+$61,392.063`), 1/3;
torrens `-$64,745.873` (CI `-$195,684.929`, `+$11,137.551`), 1/3.

Over-trading is **not** fixed; it is higher with `j_t_soc`: mean discharge EFC
10.046 vs 7.283 (+37.9%), mean total throughput EFC 19.854 vs 14.411, total
charge 10,683.7 vs 7,118.0 MWh, total discharge 10,988.3 vs 7,264.4 MWh,
mean degradation cost $2,516.94 vs $2,092.06. Per battery mean discharge EFC
(small/hornsdale/torrens): j_t_soc 14.25 / 7.56 / 8.33 vs constant
11.51 / 4.55 / 5.79.

Against PPO seed mean: `j_t_soc` mean $180,444.10 vs $133,055.82, Δ
`+$47,388.28` (CI `-$45,518.80`, `+$136,337.64`), 7/9 wins; seed-specific
ratios 1.916 / 0.774 / 2.511 (7/9, 6/9, 9/9 wins). Constant rtg0.0 vs PPO seed
mean reproduces the manuscript impact comparison: $212,791.40 vs $133,055.82,
ratio 1.599, Δ `+$79,735.58` (CI `+$29,841.61`, `+$132,932.62`), 8/9 wins;
seed ratios 2.260 / 0.913 / 2.961.

Teacher/upper-bound evidence: the existing shipped Stage-A teacher artifact is
on expanded identity (22,097.82 $/ep there), not this impact surface.
Oracle_PT replayed under impact averages `-$737,435.41` (degradation + self-
impact, not a ceiling). Oracle_MI is numerically untrustworthy (Section 3.3),
so no valid impact-aware upper bound is available for these cells.

### 3.2 / Q5 Near-zero constant fallback RTG sweep

Pre-specified small symmetric set `{-5, 0, 5}` on the nine-cell impact surface
with `reward_decay`; DT is deterministic (no DT seed dimension). PPO seed
variation is reported separately above.

| RTG | Mean profit ($/ep) | Mean deg cost | Mean EFC discharge | small / hornsdale / torrens mean profit |
|---:|---:|---:|---:|---|
| -5 | 212,812.339742 | 2,091.259 | 7.281 | 48,116.884 / 266,019.588 / 324,300.547 |
| 0 | 212,791.397617 | 2,092.058 | 7.283 | 48,098.059 / 266,007.100 / 324,269.034 |
| 5 | 212,784.951565 | 2,092.612 | 7.286 | 48,069.538 / 266,016.671 / 324,268.646 |

In-sample best on the full test set is RTG=-5 with gain `+$20.94/ep` over 0
(selection-biased). Leave-one-scenario-out selection picks -5 / 5 / -5 and has
mean held-out gain `-$8.21/ep` vs 0 (fold gains `+$25.97`, `-$41.24`, `-$9.36`).
No better validated fallback prompt is identified; keep RTG=0.0. The sweep has
no independent validation split, so the in-sample best is not an unbiased
recommendation.

### 3.4 Fixed vs decaying RTG

At RTG=0.0 on the nine-cell impact surface, fixed prompt mean
`$212,689.665246` vs `reward_decay` `$212,791.397617`; paired Δ (fixed−decay)
`-$101.732` (CI `-$309.445`, `+$79.218`), fixed wins 3/9, Wilcoxon p=0.426.
By battery: small Δ `-$3.797` (CI `-$36.142`, `+$29.746`, 1/3 wins);
hornsdale `-$58.104` (CI `-$558.488`, `+$349.665`, 2/3 wins); torrens
`-$243.296` (CI `-$685.888`, `-$10.576`, 0/3 wins). Fixed also has slightly
higher mean EFC discharge (7.289 vs 7.283) and degradation ($2,093.04 vs
$2,092.06). The effect is tiny/null overall and slightly negative for fixed
at Torrens; no evidence that decay helps materially. DT is deterministic per
cell; no DT seed interval exists. Expanded-surface fixed-vs-decay was not run
in addition to the full impact surface (compute bound; impact is the surface
where the constant fallback is actually used).

### 3.3 Oracle_MI numerical diagnosis

Fixed in code (`src/aemo_oracle_algo.py`): direct base-price-anchored impact
map, FCAS attenuation from base rather than repeated multiplication, explicit
convergence flag, price residual, profit history, iterations, and endpoint
clipping diagnostics; regression tests added. Diagnosis ran all 9 cells to 20
iterations with price tolerance 1e-3.

- Legacy (frozen canonical) Oracle_MI/PT ratios range 0.901–2.178; 4/9 cells
  exceed 100% PT (hornsdale SA1-Oct/Nov, torrens SA1-Oct/Nov).
- Corrected direct-map solve: **0/9 cells converged** in 20 iterations;
  max price residuals $38.07–$619.44/MWh; ratios 0.989–3.484; 6/9 exceed 100%
  PT. The corrected map oscillates (e.g. torrens SA1-Oct alternates between
  ~$7.47M and ~$8.43M vs PT $2.47M) rather than converging.
- Supply curves have only **4 fuel-tier points per interval** (typical tiers
  `[0, 180, 300, 999]` or `[0, 5, 15, 999]`), max adjacent cost gaps
  $699–$984/MWh, endpoint clipping at the final iterate 7.8%–61.3% of
  intervals, and zero detected monotonicity violations. The coarse step curve
  makes the best-response fixed point unstable/non-convergent at grid scale.
- **Verdict:** do not claim an Oracle_MI impact ceiling; it is not converged
  and remains numerically untrustworthy even after the algorithm bug fix.

## 3. Provenance and reproducibility

- Every generated result is listed in the root `manifest.json` (SHA-256, size,
  git commit/branch/dirty state, configs, inputs, seeds, commands, timestamps).
  External temp paths are sanitized to basenames.
- Inputs hashed include the shipped DT sidecar/config/manifest/checkpoint, the
  three tuned PPO checkpoints, the canonical/new configs, the 30 expanded
  processed-data mirror files, the 3 impact scenario caches (basenames), the
  existing frozen full_fcas metrics/logs used for counterfactual comparison,
  and the frozen canonical impact results used as legacy context.
- Raw rollouts and checkpoints remain in their ignored/private locations; they
  are not relocated or published. Compact summaries are in this directory and
  in `paper/audit/artifacts/post_arxiv_a_20261215/`.
- Reproduce the compact results from the recorded commands in
  `run_commands.txt`; exact large rollout regeneration requires the local
  checkpoints/data mirror and seed/cache environment.

## 4. Concrete verdicts

- **Did full-FCAS harmonisation change the broad-surface ordering?** No. DT
  leads the PPO seed mean under both protocols (1.69× full_fcas, 1.74×
  multi_market) and PPO seed 1 still reverses the mean under both (0.91×).
- **Is impact-aware j_t_soc better than rtg0.0?** No on this nine-cell surface:
  it wins 2/9 cells, is 15.2% lower in mean profit, and trades more (discharge
  EFC 10.05 vs 7.28; degradation $2,517 vs $2,092), including the 150 MW/250 MW
  assets.
- **Is there a better validated fallback prompt?** No. In-sample best -5 gains
  only $20.94/ep and LOSO mean gain is -$8.21/ep; keep RTG=0.0.
- **Does RTG decay help?** Not materially. Fixed vs decay difference is
  `-$101.73/ep` overall (CI includes zero), slightly negative for Torrens, with
  negligible EFC/degradation differences.
- **Is the impact ceiling numerically trustworthy?** No. Legacy Oracle_MI has
  accumulation/FCAS-attenuation bugs and exceeds PT; corrected direct-map solve
  still fails to converge on all 9 cells with coarse 4-point supply curves.
- **Are all new artifacts reproducible from the manifest?** Yes at the compact
  result level: commands, configs, seeds, git state, input/model/data hashes,
  and result hashes are recorded; manifest verification is via
  `scripts/log_artifact.py` and the frozen inputs remain untouched.

## 5. Recommended next step (ranked)

1. **No immediate follow-up claim expansion from these hypotheses**: the
   impact-aware prompt, near-zero RTG prompt sweep, and fixed-vs-decay changes
   did not yield a validated improvement; full-FCAS harmonisation did not
   change the seed-sensitive DT/PPO ordering. The Oracle_MI ceiling is unusable
   without a finer supply curve / equilibrium solver.
2. **Extra PPO seeds** if the paper wants a population-level DT-vs-PPO claim:
   seed 1 reverses the mean on expanded and impact, and three seeds cannot
   characterize seed tails; this is the highest-value statistical next step.
3. **Realised-return RTG ablation (3.5)** if the goal is mechanistic
   understanding of the prompt value signal: it requires retraining and should
   only start after permission; current inference-only evidence cannot isolate
   conditioning from policy behaviour.
4. **Mixed-corpus distillation (2.6)** lower priority: the current evidence does
   not identify a new data-mixture need from these Priority-A runs; retraining
   would also require approval.

## 6. Limitations

- Three PPO seeds only; all PPO comparisons are conditional on those observed
  checkpoints. DT is deterministic.
- Expanded random-start windows are not draw-for-draw paired across policies
  (pre-existing evaluator behaviour); the multi_market DT leg is a counterfactual
  re-pricing validated against a fresh rollout, and fresh PPO multi_market runs
  inherit random-start noise.
- The nine-cell impact stress test has three scenarios and no separate
  validation split; in-sample mode selection is selection-biased.
- Supply curves are coarse fuel-tier proxies with only 4 points per interval and
  no full market re-clear.
