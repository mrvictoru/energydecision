# Pre-registration: expanding tuned PPO seeds 3 → 5 (2026-12-16)

**Written before any seeds-3/4 identity-surface or market-impact evaluation outcome was seen.**
The training runs for seeds 3 and 4 may have completed (or be in progress) at the time this
file is written; only validation-arena learning curves/checkpoints are inspected for pre-flight
sanity, never 2024/2025 test surfaces.

## Primary question

Does the DT-vs-PPO profitability ordering persist when the tuned 4M-step PPO baseline is
expanded from three seeds (`tuned_seed0..2`) to five seeds (`tuned_seed0..4`)?

## Frozen protocol and rules

- Identical frozen protocol, data split, environment, config, hyperparameters, checkpoint
  selection rule and evaluation surfaces as `paper/audit/ppo_retrain_20261125.md`:
  `best_params.json` trial 6; 4,003,840 actual steps; seeds 3 and 4; pre-specified
  per-seed median-validation primary checkpoint rule.
- Keep the pre-specified primary checkpoint (seed 0, median validation) fixed. Do not
  re-select the "median" seed over five after seeing test outcomes.
- Do not drop cells, seeds, or surfaces; report all five seed-specific numbers.
- Do not use `default_seed*` runs in the tuned-PPO comparison.
- All seed-difference intervals and statistics are conditional on the five observed
  checkpoints; n = 5 still cannot characterise the full seed distribution and no
  population-robustness claim is made.

## Primary endpoints (pre-specified)

For each of the four identity surfaces (`standard_year_2024`, `dispatch_year_2024`,
`expanded_broad_2024`, `2025_ood`), using the same matched `(scenario, battery)` cells as
the paper:

1. **5-seed within-cell mean PPO profit per surface** and the **DT/PPO ratio of means**.
2. **Paired cell-bootstrap 95% CI** using the same method as P4: cell-level
   `DT[c] − PPO_mean5[c]` differences, 10,000 resamples, seed 42, percentile interval.
   The conditional three-seed aggregate is reproduced first as a sanity check and must
   match the canonical JSON to rounding before five-seed aggregation.
3. **Number of the four surfaces whose 95% CI excludes zero**, and per-surface **number
   of the five PPO seeds whose surface mean exceeds the DT mean** (ordering reversals).
4. **Nine-cell market-impact stress test** (`piecewise_merit_order`, 3 scenarios ×
   3 batteries): 5-seed within-cell mean PPO profit, DT/PPO ratio of means, per-seed
   ratios, cell wins, paired cell-bootstrap 95% CI (same method), and the five
   seed-specific ratios/wins.

All unrounded values are stored in JSON; display values are rounded.

## Hierarchical model (pre-specified)

On each identity surface (secondary: also the nine-cell impact surface), form the
per-seed-per-cell difference

`d[s,c] = DT[c] − PPO[s,c]`

using the same fixed DT cells and surface definitions as the paper. Fit the linear mixed
model with REML:

`d[s,c] = μ + u_seed[s] + v_cell[c] + ε[s,c]`,
`u_seed[s] ~ N(0, σ_seed²)`, `v_cell[c] ~ N(0, σ_cell²)`,
`ε[s,c] ~ N(0, σ_ε²)`.

Report:
- fixed-effect **μ̂** and its 95% CI from the REML GLS fixed-effect standard error;
- variance components **σ_seed²** (between-seed), **σ_cell²** (between-cell), **σ_ε²**
  (residual);
- a **new-seed prediction interval**, labelled **"seed-variance-aware"**: for the new
  seed's surface-average difference over the same cell set,
  `μ̂ ± 1.96 × sqrt(SE_μ̂² + σ_seed² + (σ_cell² + σ_ε²)/C)`, where C is the number of
  cells on the surface. The conditional cell-bootstrap interval is kept separate and
  clearly distinguished.

`statsmodels` is not installed in the `energydecision-gpu` Distrobox environment; the
model is therefore fitted with a documented scipy/numpy REML implementation (profiled
restricted log-likelihood over non-negative variance components, GLS mean and variance)
and unit-checked against known special cases.

## Analysis choices fixed in advance

- Pairing is within matched `(scenario, battery)` cells; no cell/seed dropping.
- Ratio of means = `DT_mean / PPO_mean`; per-seed ratio = `DT_mean / PPO_seed_mean`.
- Bootstrap: `n_boot=10000`, `seed=42`, percentile 2.5/97.5, matching P4.
- Impact uses canonical `piecewise_merit_order` cells from separate per-seed runs
  written only to new output paths.

## Explicit limitation

With n = 5 seeds, the between-seed variance estimate and the new-seed prediction
interval remain imprecise; results quantify sensitivity across the five observed tuned
checkpoints and provide a seed-variance-aware interval, not a population guarantee.
