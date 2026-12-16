# FUTURE_PLAN.md — AEMO Track Forward Plan (started 2026-08-25; reviewed 2026-10-24)

> This is the **living forward plan** for the AEMO/NEM track.
> It supersedes and consolidates the open items from:
> - `docs/aemo_research_plan.md` (historical — now **STALE**)
> - `docs/aemo_dt_preferred_policy_plan.md` (completed — now **ARCHIVED**)
> - the former `README.md` roadmap checklist
>
> Status key: ⬜ = open, 🟡 = in progress / partially measured, ✅ = done, 🔴 = on hold, 📝 = writing / meta.

> **Baseline correction (2026-11-25):** The corrected-physics DT evaluation is
> complete, but the original PPO comparator was only 204,800 unseeded default
> steps. Three tuned 4M PPO seeds now give seed-mean DT/PPO ratios of 1.70× /
> 1.20× / 1.69× / 1.60×; dispatch includes zero, and impact seed ratios span
> 0.91–2.96×. Old “all 4 + 9/9” statements below are historical, superseded by
> `paper/audit/ppo_retrain_20261125.md`. Household bucket C remains open.

> **Post-submission Priority-A update (2026-12-15):** Evidence is indexed at
> `paper/audit/artifacts/post_arxiv_a_20261215/` (raw outputs under ignored
> `eval_output/post_arxiv_a_20261215/`). The manuscript and PDF were not changed.
> Canonical expanded-full evidence is already 9-D `full_fcas`; legacy
> `multi_market` harmonisation did not change the broad-surface ordering
> (DT/PPO 3-seed mean 1.69× full_fcas vs 1.74× multi_market; PPO seed 1 still
> reverses the mean at 0.91×/0.90×). The nine-cell impact run did not validate
> `j_t_soc` as a stronger prompt: constant `rtg0.0` wins 7/9, while `j_t_soc`
> over-trades (discharge EFC 10.05 vs 7.28). The {-5,0,5} RTG sweep found no
> better validated fallback (keep 0.0), fixed-vs-decay was null/slightly
> negative, and corrected Oracle_MI still did not converge on 0/9 cells, so no
> impact ceiling is claimed. Extra PPO seeds (to five total) remain explicit
> Task 2.8 for population-level uncertainty.

> **Post-submission Priority-B update (2026-12-16):** Extra tuned PPO seeds 3
> and 4 were trained under the frozen protocol, bringing the comparison to five
> seeds; evidence is at `paper/audit/artifacts/post_arxiv_b_20261216/` (raw
> outputs under ignored `eval_output/post_arxiv_b_20261216/`). The DT remains
> above the five-seed PPO mean on all four identity surfaces (DT/PPO 1.66× /
> 1.12× / 1.54× / 1.44×) and impact (1.91×, 9/9 mean-cell wins), but the margin
> is smaller, dispatch's conditional CI still includes zero, and seed reversals
> persist (seed 1 on dispatch/expanded/2025/impact; seed 3 on dispatch/expanded;
> impact seed ratios 0.91–3.49×). Hierarchical REML μ CIs include zero on
> dispatch/expanded/2025 and all new-seed prediction intervals include negative
> differences; n=5 is still not a population guarantee. Recommendation: v2
> revision with five-seed Table 1/§6 numbers and seed-variance-aware caveats.

### Rebaseline status

| Scope | Status | Required action |
|---|---|---|
| H4.1 corpus and household DT/SB3 checkpoints | ✅ DONE (2026-09-20) | `h4_v2c` DT + 9 retrained SB3 checkpoints under corrected physics. |
| H4.2-H4.4 household forecast / PPO / evaluation surfaces | ✅ DONE (2026-09-20) | Calibrated no-forecast + TTM teachers generated and DTs retrained; the pre-fix TTM advantage does not survive (arms statistically indistinguishable at RTG −2). |
| H4.5 degradation study | 🟡 RE-PRICED (2026-09-18) | Eval-only re-price of the 5×3 existing checkpoints: all regimes net-negative, wear ~2–2.5× cheaper. Policies themselves remain pre-fix. |
| H4.7/H4.9/H4.11 deployment + long-horizon eval | ✅ DONE (eval-only, 2026-09-18) | RTE-matched oracle + calibrated `h4_v2c` DT on real 7/30/90/14 d + 1 y/180 d synth; see `workflow.md` §H4.9 bucket-A table. |
| H4.10/H4.12 fair DT-vs-RL + paired statistics | ✅ DONE (bucket B, 2026-09-20) | PPO/SAC/TD3 retrained on corrected env; no policy robustly net-positive under the wrapper; stats in `eval_output/household/h4_12_bucket_b/statistics.json`. |
| AEMO simulator identity and impact evaluations | ✅ DONE (2026-09-14) | Re-run under corrected physics; see `report.md §8.2.11`. |
| AEMO SDP-teacher / Stage C results | 🟡 REBASELINED (2026-11-25) | Corpus/checkpoint remain shipped; corrected three-seed PPO comparison is competitive but seed-sensitive. DT/PPO seed means 1.70 / 1.20 / 1.69 / 1.60×; impact 1.60× overall, seed ratios 0.91–2.96×. See the [reproduction guide](reproduction.md) and PPO audit. |
| Household teacher wear calibration | ✅ DONE (2026-09-15) | `deg_mode="step"` + `deg_calibration=0.29`; corpora regenerated and DT retrained (`h4_v2c_*`). Real-OOD net-of-wear +$93/yr vs rule −$60 (RTE-matched oracle +$690/yr). |
| Household H4.x re-runs + RTE-matched oracle | ✅ DONE (2026-09-20) | Bucket A (eval-only, RTE-matched oracle) + bucket B (retrained forecast arms and SB3) complete. Remaining household gaps: live shadow, spot pass-through, broader telemetry (bucket C). |

---

## 0. Context & Positioning (for PhD narrative)

**What we have:** A standalone planner-distilled Decision Transformer (**physics-v2 Stage C**, wear-calibrated teacher, `rtg_mode="auto"`) with seed-mean DT/PPO ratios of 1.70× / 1.20× / 1.69× / 1.60× against three tuned 4M PPO checkpoints. It leads conditionally on all four means, but dispatch's CI includes zero, PPO seed 1 reverses three means, and impact seed ratios span 0.91–2.96×. This is a credible, transparent baseline-sensitivity result, not a universal SOTA claim. The model remains `models/aemo/dt/aemo_dt_sdp_jtsoc_v2cal.pt` / HF `mrvictoru/energydecision-dt-v2-sdp`. **Household is re-baselined (buckets A+B, 2026-09-20):** calibrated `h4_v2c` teacher, RTE-matched oracle, retrained forecast arms and 9 SB3 checkpoints. Open household work is bucket C only (live shadow, spot pass-through, broader telemetry).

**What we don't have (the open problems):**

| # | Problem | Why it matters for a PhD |
|---|---|---|
| 1 | **Sim-to-real gap** — all results simulator-based | The #1 credibility gap; a safety-wrapper + real settlement validation is the path to "deployable" |
| 2 | **Broad-surface FCAS under-bidding** — historical 27-scenario 3-D `multi_market` snapshot; corrected 30-scenario 9-D `full_fcas` evaluation and PPO retrain now use a harmonised protocol | Canonical full-FCAS comparison is DT/PPO 1.69× seed mean but remains seed-sensitive; data quality and FCAS coverage are open research directions, not a protocol artifact |
| 3 | **`j_t_soc` impact behaviour (revised)** — the reported "collapse" was a `return_scale` evaluation bug (B8); explicit `j_t_soc` is impact-viable but validated (2026-12-15) to over-trade and lose to constant `rtg0.0` on the nine-cell stress test | Open work: per-surface/battery mode selection or a stronger impact-aware cost-to-go |
| 4 | **Oracle_MI fixed-point artifact** — >100% PT at 150 MW+ | Code fixed + diagnosed (2026-12-15), but 0/9 cells converge on the coarse 4-point supply curves; no reliable ceiling yet |
| 5 | **Full_fcas broad surface** — resolved (2026-12-15): canonical expanded-full is already 9-D `full_fcas`; same-checkpoint legacy `multi_market` comparison agrees on ordering | Evidence in `paper/audit/artifacts/post_arxiv_a_20261215/`; no longer a protocol-asymmetry gap |
| 6 | **Multi-agent NEM** — no learned multi-BESS interaction | Genuine research frontier with your impact model |
| 7 | **Offline-Q (IQL/CQL) vs planner-distillation** | Never tried; clean methods comparison on same ceiling |
| 8 | **PPO seed uncertainty — five tuned seeds evaluated (2026-12-16)** — seed-mean ordering persists (1.66× / 1.12× / 1.54× / 1.44×; impact 1.91×), but seed reversals persist (seed 1 on dispatch/expanded/2025/impact; seed 3 on dispatch/expanded) and hierarchical new-seed prediction intervals include negative differences | Treat as seed-sensitive average evidence, not population-level dominance; n=5 still cannot characterise the full seed distribution |

---

## 0.1 Household DT Validation Status

This table consolidates the household-track evidence behind the deployment
readiness decision. "Successful" means the specific validation objective was
met; it does not necessarily mean that the DT is production-ready.

> **Superseded (2026-09-18/20).** The quantitative values in this table
> (e.g. +A$2.7/+A$1.1/+A$4.44/yr directional and gate, +A$3.55/+A$3.70/yr fair
> DT, +A$6.08/yr shadow, +A$22–61/yr directional synthetic) were computed under
> the pre-fix pipeline and are retained as history. Under corrected physics with
> the calibrated `h4_v2c` DT and an RTE-matched oracle, the inference-time and
> wrapped surfaces are net-negative (30 d −$54, 90 d −$103, shadow −$45; no
> policy robustly net-positive under the wrapper). See
> `docs/household/workflow.md` §H4.9 (buckets A/B) and `report.md` §8.1.2.

| Validation area | Status | What has been established | Still required |
|---|---|---|---|
| Hard SOC limits | ✅ Successful | Unsafe SOC states are clipped, logged, and exposed through step metadata. | Shadow-mode confirmation with real telemetry. |
| SOC safety penalty | ✅ Implementation validated | The penalty is applied consistently and can provide a training signal. | Demonstrate through retraining that the policy learns to avoid unsafe requests. |
| Raw long-horizon evaluation | ✅ Diagnostic success | Exposed the original DT's over-cycling and degradation-adjusted economic weakness. | Use the finding to assess improved policies, not the raw DT alone. |
| RTG prompt sweep | 🟡 Partial | `RTG=-4` was the best tested prompt, but prompting alone did not solve over-cycling. | No further prompt-only work unless later evidence requires it. |
| Combined throughput projection | 🟡 Partial | Bounded wear and improved larger-capacity cases without retraining. | Keep as comparator; 5 kWh real economics remain marginal. |
| SOC-aware action projection | ✅ Successful | Actions are made SOC-feasible before `env.step()`, eliminating environment SOC clips in tested runs. | Confirm projection behavior in shadow mode. |
| Directional throughput budgeting | 🟡 Promising | Independent `0.05` charge / `0.05` discharge limits improved all four 180-day synthetic capacity cases. | Validate longer real-data behavior. |
| Calendar-day budget accounting | ✅ Successful | Irregular and missing timestamps no longer distort daily throughput resets. | Continue monitoring with real telemetry. |
| Real-data directional evaluation | 🟡 Partial | Twelve 30-day windows and three 90-day windows achieved zero SOC clips, zero safety penalty, and approximately `0.04999` / `0.049974 EFC/day`; net savings were approximately +A$2.7/year and +A$1.1/year respectively. | Expand seasonal coverage and compare directly against the same-window combined projector. |
| Matched-capacity synthetic evaluation | ✅ Successful on tested surface | Directional net savings were approximately −A$0.9, +A$22.2, +A$42.5, and +A$61.4/year for 5/10/15/20 kWh systems. | Confirm transfer to real households. |
| Hardware versatility | 🟡 Partially validated | Inference-time controls operate across 5–20 kWh and 3.3–7 kW configurations. | Validate model mismatch and real hardware constraints. |
| Price-aware gating | 🟡 Promising | A threshold sweep rejected `$0.35/kWh` discharge gating as too restrictive; the `$0.30/$0.10` gate improved the same three 90-day windows to approximately +A$3.7/year, then improved all twelve 30-day real windows to approximately +A$4.44/year versus +A$2.69/year without gating and about +A$3.82/year for the combined comparator. Throughput remained 0.049992 EFC/day with zero SOC clips/safety penalty. | Validate the selected gate in shadow mode and under broader tariff/forecast conditions before making it a deployment default. |
| Multi-seed RL baselines | 🟡 Fair synthetic and limited real-OOD deployment comparison complete | Three seeds each at 250k timesteps completed for PPO, SAC, and TD3 on the H4.1 training corpus. The matched comparison applies identical 1%–99% SOC, independent 0.05 charge/discharge EFC/day, and `$0.30/$0.10` price-gate wrappers. On ten shared 90-day synthetic windows, DT (`rtg=-4`) achieved +A$3.55/year with 0.04997 EFC/day, 0 SOC clips, and 0 safety penalty. On the available four-window, 30-day real-OOD surface, DT achieved +A$3.70/year with 0.04999 EFC/day, 0 SOC clips, and 0 safety penalty; PPO/SAC remained mixed across seeds and TD3 was under-active. Paired bootstrap/Wilcoxon analysis found significant synthetic DT advantages against selected weaker seeds, but no significant real-OOD differences (`n=4`). | Treat the real result as limited transfer evidence, not a definitive seasonal claim; live shadow mode is unavailable with the current hardware interface. |
| Real-household shadow mode | 🟡 Offline proxy complete | Five contiguous 14-day real-data windows replayed the selected gate with 0.049997 EFC/day, zero SOC clips, zero safety penalty, and approximately +A$6.08/year annualized net savings. | Run a true live telemetry shadow for approximately 14 days; the repository currently has no device-control/stream interface. |
| Retraining benefit | ⬜ Deferred | Inference-time controls have not yet justified a training change. | Retrain only after shadow or gating results identify a specific gap. |

The current evidence supports **safe inference-time experimentation**, not
closed-loop deployment. The next gates are longer real-data validation,
price-aware gating, and shadow mode; stronger RL baselines are needed for
comparative claims, but are not a safety prerequisite.

---

## 1. Sim-to-Real Readiness (Priority 1 — PhD Flagship)

| ID | Task | Target | Notes |
|---|---|---|---|
| 1.1 | **Settlement-grade backtest** — compare simulator revenue against AEMO settlement data for Dalrymple North (same 2024 windows) | Close sim-vs-real revenue gap; produce calibration curve + uncertainty bounds | Data exists; need AEMO settlement API or manual CSV match |
| 1.2 | **Safety wrapper / constrained policy** — `ConstrainedAEMOAgent`: profit s.t. degradation budget ≤ B, SOC ∈ [guardrail], FCAS enablement ≤ cleared limits | Move from "reward shaping" to hard constraints; CMDP formulation; Certify on expanded surface | Reuses J_t(soc) as cost-to-go; add barrier/penalty functions |
| 1.3 | **Robustness benchmark suite** — adversarial price paths, held-out years (2022, 2023), FCAS-spike regime stress, market regime shift (pre/post-2024 rules) | "Robustness under regime shift" as first-class evaluation axis | Extend `scripts/regime_shift_eval.py` |
| 1.4 | **Hardware-in-the-loop feasibility** — partner with a BESS operator or use public FCAS enablement logs for closed-loop replay validation | Even a single pilot trace with real telemetry > "sim only" | Optional but high impact |

---

## 2. Broad-Surface FCAS Gap — Breaking the Behaviour-Cloning Ceiling

| ID | Task | Target | Rationale |
|---|---|---|---|
| 2.1 | ✅ **Full_fcas broad-surface evaluation (DONE 2026-12-15)** — canonical `configs/aemo_autoresearch_evaluator.sdp_teacher_expanded_full.json` already uses `action_mode=full_fcas` (9-D); verified shipped DT/3-seed PPO artifacts and added same-checkpoint legacy `multi_market` comparison | Ordering unchanged (DT/PPO 3-seed mean 1.69× full_fcas vs 1.74× multi_market; PPO seed 1 still 0.91×/0.90×). The old `expanded_rtg10.json` note was stale (27 scenarios, legacy PPO, constant RTG=10) | Closed; evidence in `paper/audit/artifacts/post_arxiv_a_20261215/` |
| 2.2 | **Offline-Q baseline (IQL/CQL)** — implement IQL on the 2,425-ep FCAS-rich corpus; compare to planner-distillation on same data | Clean methods paper: planner-distillation vs offline-Q on same ceiling | Never tried in repo; clean comparison on same data |
| 2.3 | **Spike-risk conditioning (Exp 6 revisit)** — add distributional spike-risk token (volatility + time-of-day + headroom) to modern v2; test on expanded 2024 & 2025 OOD | Exp 6 deferred in plan; TTM point forecasts failed because FCAS spikes are unpredictable — risk scalar may work | Low effort if generator from Phase 6 usable |
| 2.4 | **Reward-weighted regression** — upsample high-FCAS-revenue trajectories in loss (PPO best rollouts, FCAS-heavy policies) | Data-side lever; "better offline data" without new generation | Low effort; `transformer_training.py` supports sample weighting |
| 2.5 | **FCAS-spike period dataset** — curate episodes from high-FCAS months (Nov 2024, May 2024, Sep 2024) for targeted retrain | Targeted data quality > brute-force volume | PPO FCAS $35.5k in Nov vs DT $3.5k — that's the gap |
| 2.6 | **Mixed-corpus distillation** — train the student on a mixture of SDP-teacher trajectories and RL-policy trajectories (PPO/SB3), to test whether the teacher's FCAS bidding and the policies' energy behaviour are complementary | Best-of-both corpus; compare against the pure-teacher shipped model on the 4 identity surfaces + impact gate | Never tried; D4 ruled out *within-cloning* re-composition only, not teacher+policy mixing. Named in the preprint conclusion as future work |
| 2.7 | **Controlled architecture-transfer study** — compare the shipped 8×768 GQA/RoPE/QK-Norm/SwiGLU backbone with selected newer sequence-model designs under matched data, training budget, and evaluation | Determine whether architecture changes add value beyond the current planner-distilled policy; report parameter/compute trade-offs on the four identity surfaces and impact gate | Exploratory post-preprint direction, not a claim that the current backbone is obsolete or that architecture is the present bottleneck; hold data and protocol fixed |
| 2.8 | ✅ **Extra PPO seeds (seeds 3 and 4) (DONE 2026-12-16)** — trained both tuned 4M-step PPO checkpoints cleanly (4,003,840 steps, no re-runs) and reran identity + impact paired/hierarchical statistics | **Outcome:** 5-seed DT/PPO ratios 1.66× / 1.12× / 1.54× / 1.44×; three conditional CIs exclude zero (dispatch includes zero); impact 1.91×, 9/9 mean-cell wins, seed ratios 0.91–3.49×. Ordering persists on seed means but seed reversals persist (seed 1 and seed 3); hierarchical μ CIs include zero on dispatch/expanded/2025 and all new-seed prediction intervals include negative values | Evidence: `paper/audit/artifacts/post_arxiv_b_20261216/`; n=5 still not a population guarantee; recommended v2 update |

---

## 3. Impact-Aware Policy & j_t_soc Failure Mode

| ID | Task | Target | Status |
|---|---|---|---|
| 3.1 | **Impact-aware J_t(soc) table (H1)** — mechanism present and impact-aware via `compute_cost_to_go_table` / `env._impact`; validated on the nine-cell stress test (2026-12-15) | **Outcome (negative):** j_t_soc wins 2/9 vs constant `rtg0.0`, mean \$180,444 vs \$212,791, and over-trades (discharge EFC 10.05 vs 7.28; degradation \$2,517 vs \$2,092), including 150/250 MW assets | ✅ Validated (2026-12-15): does **not** fix over-trading; keep constant fallback under impact. Evidence: `paper/audit/artifacts/post_arxiv_a_20261215/` |
| 3.2 | **Surface-aware mode gating (H3)** — `rtg_mode="auto"` ships; validate fallback RTG=0.0 and sweep near-zero fallback prompts on impact surface | **Outcome (2026-12-15):** sweep `{-5, 0, 5}`; in-sample best −5 gains only +\$20.94/ep vs 0; LOSO mean gain −\$8.21/ep; no validated better prompt | ✅ Evaluated (2026-12-15): keep fallback RTG=0.0; in-sample selection is selection-biased |
| 3.3 | **Oracle_MI numerical fix** — fixed-point solve exceeded 100% PT at 150 MW+; diagnose supply-curve granularity / tolerance / sign / clipping | **Outcome (2026-12-15):** accumulation and repeated FCAS-attenuation bugs fixed + convergence/price-residual diagnostics and tests added; direct base-anchored solve still **0/9 converged** with 4-point supply curves and \$699–\$984/MWh tier gaps | 🟡 Diagnosed/code fixed (2026-12-15); ceiling remains unusable until convergence is demonstrated |
| 3.4 | **Dynamic RTG prompting** — compare fixed RTG prompt vs training-time/inference decaying RTG (`reward_decay`, `stable_rtg_update`) | **Outcome (2026-12-15):** explicit `rtg_update_mode="fixed"` added; nine-cell impact RTG=0.0 fixed−decay Δ = −\$101.73 (95% CI [−\$309, +\$79]), fixed wins 3/9; slightly negative at Torrens. Expanded fixed-vs-decay not separately rerun | ✅ Evaluated (2026-12-15): decay does not materially help; null/slightly negative |
| 3.5 | **Realised-return RTG ablation (value- vs return-conditioned DT)** — retrain the same 8×768 model on the same SDP corpus with returns-to-go computed from the logged `reward` column (Chen et al. recipe) rather than the planner's `rtg_value` (−J_t(soc)); compare on the four identity surfaces + impact gate. Separates planner imitation from the value-prompt contribution and pre-empts the reviewer question about departing from standard return conditioning. Note: `--rtg-source constant` only warns for corpora that already contain `rtg_value` (datasets are built before the flag resolves), so a faithful run needs a corpus without that column or a load-time drop. | Quantify how much of the gain is the prompt vs the teacher | Open |

---

## 4. Research Publications & Dissemination (PhD Portfolio)

| ID | Target | Venue | Status |
|---|---|---|---|
| 4.1 | **Benchmark paper**: "A Degradation-Aware Benchmark for Multi-Market BESS Dispatch in AEMO/NEM" — Stage C result + evaluation protocol + statistical rigor | NeurIPS Datasets & Benchmarks / ACM e-Energy / IEEE Trans Smart Grid | 📝 Writing |
| 4.2 | **Method paper**: "Distilling a Planner into a Decision Transformer for Multi-Market Battery Dispatch" — SDP distillation + J_t(soc) + impact gate | ICML / NeurIPS / ICLR | 📝 Writing |
| 4.3 | **Multi-agent NEM paper** — "Learned Market Power: Multi-BESS Coordination under Merit-Order Impact" — MARL with your impact model | ICML / NeurIPS / AAMAS | ⬜ Proposed PhD direction |
| 4.4 | **Offline-Q vs Planner-Distillation** — IQL/CQL vs SDP-distillation on same FCAS-rich data + impact surface | ICML / NeurIPS | ⬜ Proposed |
| 4.5 | **Website as academic project page** — add BibTeX, citation block, "applying for PhD at X" framing | Project page | 📝 Writing |

---

| 🔵 **H4.8** | **Cycle-throughput / capacity-fade telemetry** — already implemented in evaluator (`_cycle_metrics_from_logs`, `segment_efc`, `segment_cycles`, `segment_capacity_fade`, `mean_efc_per_day`, etc.). | Use the new per-window cycle metrics to strengthen H4.5 claims with direct mechanism evidence. | ✅ Implemented (eval script + `h4_degradation_study.py` aggregation). |
|  |  |  |
| **H4.8** | **Production hardening — deployment readiness checklist** | **Progress:** (1) ✅ Hard SOC limits implemented in `EnergySimEnv.step()` with validated `soc_min`/`soc_max`, default clipping + `logging.warning`, opt-out via `enforce_soc_limits=False`, `SafetyViolation` API type, and a calibrated A$0.25 `soc_limit_penalty`; reward info exposes clipping metadata. **Remaining:** (2) 30-day shadow-mode eval with realistic price/solar noise; (3) multi-seed PPO/SAC/TD3 baselines; (4) 14-day sim-to-real shadow analysis; (5) H4.6 spot-price pass-through + TTM gap adapter. | **Hard constraints:** no retraining for (1)-(4); shadow-mode deploy on 1 real home for 14 days before any closed-loop trial. |
|  |  |  |
| **H4.9** | **Long-horizon evaluation** — 30-day / 90-day / 1-year evaluation horizons with realistic seasonal price/solar profiles. 7-day windows are too short for degradation economics to converge. | **Evaluation complete, readiness gap identified:** 30-day real-normalized OOD on 4 windows and 90-day real-normalized OOD on 3 windows show that the DT achieves the lowest gross energy bill but over-cycles (about 1.14 EFC/day at 90 days), making its degradation-adjusted net bill worse than PPO and no-battery. The 1-year held-out H4.1 synthetic test is positive for DT (about A$503/year net savings) but uses episode-specific 20 kWh batteries and is not directly comparable to the 5 kWh real surface. Artifacts: `eval_output/household/h4_9_pilot_{30d,90d,1y_synth}/summary.json`. No retraining was used. **Diagnostic update:** evaluator safety telemetry and RTG sweep (`-4,-2,-1,0,+1`) under 1%–99% SOC bounds found `-4` best but still negative after degradation. An inference-time daily-throughput sweep selected **0.10 EFC/day**; the constrained DT gave A$1,607/year at 5 kWh (A$10.5 loss), A$1,591 at 10 kWh (A$5.6 savings), A$1,574 at 15 kWh (A$23.2 savings), and A$1,548 at 20 kWh (A$49.3 savings), with about 0.07–0.08 EFC/day and zero clipping on the larger systems. **Matched-capacity synthetic validation:** ten held-out 180-day windows with explicit 5/10/15/20 kWh overrides produced approximately −A$3.5, +A$4.1, +A$14.6, and +A$34.6/year net savings respectively at 0.10 EFC/day; mean EFC was stable at about 0.0506/day. The 20 kWh case had no SOC clips; smaller cases had initialization-related lower-bound clips in one window. **Implemented next diagnostic:** the projector now enforces exact SOC-feasible action bounds before the environment step and reports `action_soc_projected_steps`. The 30-day endpoint reruns with SOC-aware projection removed all environment clips and gave approximately +A$0.2/year (5 kWh) and +A$41.4/year (20 kWh). A fair directional ablation using 0.05 charge + 0.05 discharge EFC/day improved net savings to approximately +A$0.9/year and +A$60.1/year at 5 kWh and 20 kWh respectively, with zero SOC clips and observed discharge EFC near 0.05/day. **Real-data correction:** calendar-date budget resets eliminated the irregular-timestamp accounting artifact; twelve 30-day windows held discharge throughput to 0.04999 EFC/day with zero SOC clips and +A$2.7/year net savings, below the prior combined-budget real result of about +A$3.8/year. **Next:** retain the combined projector as the current economic default, keep directional budgets as a safe experimental option, and validate the matched-capacity 180-day directional surface before adding price-aware gating or retraining. |
| **H4.9.1** | **Directional throughput validation** — matched-capacity 180-day evaluation using independent `0.05` charge and `0.05` discharge EFC/day budgets. | **Complete:** on the same ten held-out windows, net savings were approximately −A$0.9, +A$22.2, +A$42.5, and +A$61.4/year for 5, 10, 15, and 20 kWh systems respectively, versus −A$3.5, +A$4.1, +A$14.6, and +A$34.6/year for the combined `0.10` budget. Mean EFC stayed at 0.049945–0.049947/day with zero SOC clips. Directional budgeting is the preferred inference-time candidate for matched-capacity synthetic evaluation; retain the combined projector as the real-data comparator and proceed to shadow-mode/price-aware validation before retraining. |
| **H4.10** | **Multi-seed PPO/SAC/TD3 baselines** — three seeds × three algorithms at 250k steps on the H4.1 corpus, followed by a shared-wrapper comparison. | **Complete for the reduced synthetic surface:** DT was evaluated on three deterministic 180-day windows and all nine SB3 checkpoints were aggregated on those same windows. Broader seasonal and real-OOD comparison remains open. |
| **H4.11** | **Sim-to-real shadow mode** — 14-day shadow deployment on 1 real household (log actions, don't control). Validate sim-to-real gap on price/solar forecast errors, model mismatch, degradation model mismatch. | Single highest-impact sim-to-real step; gate before any closed-loop trial. |
|  |  |  |
## 5. Engineering / Rigor / Reproducibility

| ID | Task | Priority |
|---|---|---|
| 5.1 | ✅ **Artifact provenance** — checksums + config logging for datasets, models, eval outputs (roadmap item). `scripts/log_artifact.py` added 2026-12-15 with SHA-256/git/config/seed/command/timestamp manifest + tests; used for post-submission evidence (`paper/audit/artifacts/post_arxiv_a_20261215/manifest.json`) | ✅ Done (2026-12-15) |
| 5.2 | **Statistical confidence on Stage C headlines** — bootstrap CIs + paired Wilcoxon already done via `scripts/stagec_statistical_significance.py`; ensure CI reported in report.md §8.2.10 | ✅ Done (2026-08-23) |
| 5.3 | **Long-context DT sweep** — ctx=288/576/1008/2016 on modern v2 8×768 with FCAS-rich data (ctx=2016 now feasible on 22 GB) | Medium |
| 5.3 | **Multi-agent extension** — PettingZoo parallel `SolarBatteryEnv` + AEMO equivalent; curriculum from single to multi | PhD direction |
| 5.4 | **Per-region RRP generator** — unblocks Phase 6/7 synthetic FCAS; needed for realistic long-horizon synthetic data | On hold |

---

## 6. Quick Wins (1–2 days each)

| ID | Task |
|---|---|
| Q1 | **Citation/BibTeX block on website** — add to `index.html` footer + `report.md` |
| Q2 | ✅ **Full_fcas broad-surface eval** (Task 2.1) — done 2026-12-15: canonical `expanded_full` already 9-D full_fcas; same-checkpoint legacy multi_market comparison confirms ordering unchanged (seed-sensitive) |
| Q3 | ✅ **Artifact provenance script** — done 2026-12-15: `scripts/log_artifact.py` records SHA-256, configs, git commit/state, seeds, commands, timestamps; tests + post-submission manifests added |
| Q4 | **Website: add BibTeX block + "Applying for PhD at [X]" framing** |
| Q5 | ✅ **RTG decay vs fixed sweep** (Task 3.4) — evaluated 2026-12-15 on the nine-cell impact surface: fixed−decay Δ −\$101.73/ep (CI includes 0), 3/9 wins, null/slightly negative; expanded fixed/decay not separately rerun |

---

## 6b. Household Track — Modern Real-Data Rebuild (Priority 2, parallel with AEMO)

> **Motivation:** the Ausgrid benchmark (2010–2013, 300 homes, half-hourly) predates
> the collapse of Australian feed-in tariffs (~20¢ → ~5¢/kWh) and the rise of small
> home batteries. The economics are arguably obsolete. We have access to a real
> household (solar + small home battery) telemetry from **2019 onward**, downloadable
> weekly as high-resolution CSVs from an online portal.

### Why this is easier than AEMO

| AEMO element | Household equivalent |
|---|---|
| FCAS co-optimization (9-D coupled action) | **Gone** — 1D dispatch action, no headroom coupling |
| Price forecasting / SDP MC scenarios | **Trivial** — ToU tariffs are deterministic schedules; uncertainty shifts to solar/load |
| Dalrymple dispatch replay | **The household's actual battery operation** — real ground truth for the replay-gap study |
| Planner distillation + J_t(soc) + CI discipline | Ports directly — `src/sdp_algorithm.py` / MRDP already support the household env |

### Research questions

1. **Does the Ausgrid-era result survive a decade?** Retrain/evaluate old baselines on 2019+ data under modern tariff economics. Expectation: the old DT's learned behaviour does not transfer — a motivating distribution-shift finding.
2. **How suboptimal is real home-battery operation?** Replay the household's actual battery actions vs optimized policies on identical windows → "real households leave $X/year on the table" (household analog of the Dalrymple-North comparison, with ground truth).
3. **Does planner distillation transfer across scales?** Port the full Stage C recipe: SDP-teacher trajectories → standalone DT → J_t(soc)-style cost-to-go prompting (exact here, since ToU is deterministic). Compare against cloning-era DT on the same data.
4. **Degradation realism at home scale.** Small LFP battery cycled daily; high-resolution data enables sharper rainflow counting and calendar+cycle aging (`RealWorldBESSDegradationModel`) — relatively more important than in grid-scale arbitrage.

### Phased checklist

| Phase | Task | Notes |
|---|---|---|
| ✅ **H0** | **Data pipeline**: SMA 'Energy balance - Day' parser (`src/household_ingest.py`) — 12-h dotted clock, [W]/[kW] variants auto-scaled, battery SOC/power channels preserved; year dataset builder (`build_year_dataset`): merge/dedupe/convert kW→kWh + day-ahead persistence `FutureSolar`/`FutureLoad`; privacy-anonymized manifest. **First real year ingested: 365/365 days, 105,108 rows, zero gaps** (2025-08-25 → 2026-08-24, VPP household). Env smoke-tested end-to-end on the full year (12-D obs, 5-min steps inferred correctly). | Done |
| ✅ **H0** | **Privacy guardrails**: raw + normalized telemetry gitignored under `data/household/real/`; only the anonymized manifest (`sma_<date>` identities, sha256 checksums) is committed; privacy leak test enforced. Protocol: `docs/household/real_data_protocol.md`. Data source is a **VPP-coordinated** battery (grid-charging schedule) — noted for H3 interpretation. | Done |
| ✅ **H0** | **Gap & disconnection guards**: raw exports contain month-scale holes (renovation disconnection) and offline periods log as hard zeros, not NaN. Defenses: `find_gap_boundaries`/`split_segments` (>90-min timestamp jumps → contiguous episodes with `SegmentID`, DST-passing threshold); seam-row kW→kWh conversion capped at nominal step; `drop_dead_runs` removes sustained all-zero stretches (HouseLoad AND SolarGen == 0 for ≥2h); per-file `exact_zero_rows` (sustained) and `suspect_zero_rows` (isolated ≤10-min all-zero runs flanked by normal data, interpolated as dropped samples) manifest stats. Ingest CLI supports `--start-date`/`--end-date` range filtering. Env must always run per-segment. Corpus: 1,153 days (2023-02-24 → 2026-08-24), 319,170 rows, 5 segments; 105 isolated zero-rows across 101 files interpolated. | Done |
| ✅ **H1** | **Re-established legacy benchmark**: existing rule, perfect-foresight oracle, SB3 PPO, and cloning-era DT evaluated on five gap-separated real OOD segments at 5 kWh / 3.3 kW under the legacy flat 30c/5c tariff. Annualized bootstrap results: no battery $1,254 (95% CI $700–$1,894), rule $1,185 (saves $70), PPO $1,252 (saves $2), DT $1,260 (loses $6), oracle $525 (saves $729). | Confirms the Ausgrid-era PPO/DT policies do not generalize to modern telemetry; H2 retraining is required |
| ✅ **H1.5** | **Synthetic diverse-household generator** — see detailed plan below | Core generator, G1–G6 gates, env-view export, OOD holdout, and reproducible corpus CLI implemented; optional Granite TTM adapter remains separately provisioned |
| ✅ **H2** | **SDP-teacher distillation transfer test completed — POSITIVE TRANSFER**: checkpoint-specific configs now persist alongside weights (`h2_*_model_kwargs.json`); 840/180 synthetic teacher episodes regenerated under realistic tariff (31.042c import, free 11:00–14:00, 1c FiT) with correct RTE=0.80; inference precomputes exact segment-local `-J_t(soc)` prompt per calendar day. **Standard-RTG baseline on 2×128 ctx60 achieves +$254/yr** (beats rule +$82, 28% of oracle gap). **J_t(soc) on 8×512 ctx576 with corrected RTE=0.80 achieves +$300/yr** (3.6× rule, 24% of oracle gap). Both models beat rule and demonstrate successful planner-distillation transfer at household scale. | Distillation transfers across scales when: (1) config persists correctly, (2) RTE matches env (0.80), (3) model capacity ≥ AEMO-scale (8×512/ctx576), (4) teacher data uses realistic tariff. J_t(soc) inference works but requires sufficient model capacity; standard-RTG remains a strong baseline.
| ✅ **H3** | **Replay-gap analysis completed**: deterministic 5-minute optimizer compares recorded VPP actions with re-optimized dispatch per contiguous real day. At 5 kWh / 3.3 kW / 0.80 RTE: observed-to-optimal gap is **$355/yr** with free 11:00–14:00 pricing (95% bootstrap CI $342–$368 over 1,084 complete days); **$214/yr** under flat pricing. Spot pass-through remains pending a time-aligned retail spot-price series. |
| ✅ **H3** | **Tariff-policy experiments**: flat and realistic free-window ToU sweep implemented in `scripts/evaluate_household_tariffs.py`; prices are re-derived rather than using stored 0.30/0.05 defaults. | Spot pass-through remains pending a time-aligned retail spot-price series. |

### Household follow-on work (H4 — bring household evidence to AEMO standard)

H0–H3 establish a working household pipeline and a positive distillation
signal, but the evidence is not yet comparable to the AEMO track's
multi-surface result. The current synthetic corpus is fixed at seven-day
episodes, the forecast channels use a simple persistence baseline, and the
PPO comparison is the legacy checkpoint rather than a policy freshly trained
on the modern synthetic corpus. These are research gaps, not implementation
failures.

| ID | Next experiment | Acceptance criteria |
|---|---|---|
| ✅ H4.1 | **Horizon- and scenario-diverse synthetic corpus** — generate episodes spanning one week, several weeks, roughly six months, and multi-year horizons across the existing five archetypes, seasons/day-types, appliance recipes, solar sizing/orientation, and battery configurations. Preserve contiguous calendar order within each episode and record horizon, source dates, tariff, battery size, degradation model, and seed in the manifest. The first H4.1 build also supplies the held-out synthetic surfaces for H4.4 evaluation. | Degradation and calendar aging affect the objective and learned policy; no horizon/scenario leakage across train/validation/test; short- and long-horizon results reported separately. **Done (2026-09-01):** full build at `data/household/synth_h4_1` — 240 episodes (5 archetypes × 4 seasons × 3 capacities × horizons 1w/2w/6m/2y; 55,860 episode-days), schema-v2 manifest with per-episode horizon, degradation (`calendar_cycle_rainflow`, life cost $5,000), solar, appliance and provenance params; splits 165/35/40 with the same 158 real source dates held out for OOD. Note: 23/40 train 2y episodes terminate early (`total_degradation >= 1.0`) — degradation exhaustion is a genuine long-horizon signal, identically present in all forecast variants. |
| ✅ **H4.2** | **Forecast ablation and improved forecast generation** — inference-only substitution showed no value from the old forecast fields, so three matched 8×512/context-576 policies were retrained. Granite TTM-R3 runs offline in an isolated CUDA Distrobox and improved real-OOD solar/load MAE by **39.2%/17.5%** over current-value persistence. Under causal standard RTG at the shared training-median prompt (RTG=−2), annualized savings were **TTM +$258.50**, **24-hour persistence +$216.74**, and **no forecast +$155.12**. TTM beat persistence by **+$41.75/yr** (95% CI **+$16.56–$69.43**, 9/10 wins, p=0.0068) and no forecast by **+$103.37/yr** (95% CI **+$78.23–$127.67**, 10/10 wins, p=0.0010). The oracle-assisted J_t(soc) comparison independently favored TTM by +$117.36/year. | Matched standard-RTG controls establish that forecast features are useful and TTM adds value beyond 24-hour persistence. Keep the offline TTM channels in the household observation pipeline. RTG prompt sensitivity and the current single-household OOD surface remain explicit H4.4 limitations. |
| ✅ **H4.3** | **Fresh modern-data SB3 baseline** — fresh PPO was trained for 250k steps on the H4.1 train split with 12 parallel CPU environments and evaluated at the matched 5 kWh/3.3 kW configuration. On the five real OOD segments it saves **+$27/yr**, below the rule **+$81/yr** and H2 DT **+$300/yr**; the legacy PPO remains only a historical transfer baseline. | Initial fresh-PPO comparison complete; retraining SB3 alone does not solve household transfer. Longer/multi-seed PPO and optional SAC/TD3 remain follow-ups after forecast and degradation studies. |
| ✅ **H4.4** | **AEMO-equivalent household evaluation surfaces** — full-corpus (H4.1) matched three-way forecast comparison plus fresh full-corpus PPO, evaluated on the fixed 10-window real-OOD surface and a 20-window synthetic-test surface with per-episode battery configs. | **Done (2026-09-02).** Matched standard-RTG DTs (8×512/ctx576, shared RTG=−2 from training median −1.78) on real OOD: **TTM +$357.29/yr, 24h-persistence +$309.35/yr, no-forecast +$310.90/yr, fresh full-corpus PPO +$23.66/yr, rule +$58.03/yr, oracle +$738.96/yr**. TTM beats persistence by **+$47.94/yr** (95% CI +$27.99–$67.59, 9/10, Wilcoxon p=0.0020) and no-forecast by **+$46.39/yr** (95% CI +$23.78–$68.91, 9/10, p=0.0020). Persistence≈no-forecast now collapses (−$1.55, p=0.46): with diverse data only the genuinely better TTM channel helps. All savings are higher than the H4.2 7-day-corpus run (TTM +$98.79), confirming the offline-forecast benefit generalizes beyond the controlled corpus. **Limitation:** on the synthetic multi-battery test surface the three DTs are statistically indistinguishable (TTM−no_forecast −$15.49/yr, p=0.86; per-horizon mixed) — the forecast advantage is proven on the held-out real household, not yet on the broad synthetic surface. Commands in `workflow.md` §6c; artifacts `eval_output/household/h4_4_*`, `models/household/dt/h4_4_*`. |
| ✅ **H4.5** | **Degradation-aware policy study** — compare degradation disabled, cycle-only, calendar-plus-cycle, and realistic battery-life-cost settings across the horizon-diverse corpus. | **Done (2026-09-06).** Final definitive run: 5 conditions × 3 seeds on the fixed 10-window real-OOD surface, using the 24-hour persistence forecast channels (not the TTM sidecar — comparable to H4.4 only in surface, not forecast input), with the evaluator now reporting both **grid-bill-only savings** and **net-of-wear savings** (each policy’s actual `info["step_degradation"]` × default A$5,000 life cost) plus **cycling-mechanism metrics** (EFC/day, rainflow cycles/day, capacity fade/day). Net-of-wear economics (A$/yr vs no battery): degradation disabled **−A$401.1**, cycle-only **−A$494.9**, full realistic **−A$469.5**, high cost (**A$10,000**) **−A$459.8**, low cost (**A$1,000**) **−A$647.0**. Grid-bill-only means: disabled **+A$364.9**, cycle-only **+A$310.3**, full realistic **+A$369.7**, high cost **+A$321.7**, low cost **+A$270.8**. Headline: **every condition is negative net-of-wear** — short-window arbitrage does not pay for its own wear under any regime. The earlier "disabled = hardest cycler" hypothesis is **not** supported: EFC/day is flat (1.02–1.12) and disabled is actually the *lowest* (1.02); cycle counts overlap across conditions within-seed (2.8–6.2). The A$1,000/A$10,000 inversion does **not** survive across seeds — no dose-response claim. Grid-bill pairwise examples: full_realistic vs low_cost **+A$98.9/yr** (95% CI A$67.6–A$131.9, p=0.0010); disabled vs cycle_only **+A$54.6/yr** (CI A$20.8–A$87.1, p=0.0137). Net-of-wear pairwise intervals span both signs (noisy at 7-day windows). Final result supersedes the earlier single-seed pilot. Artifacts: `results/h4_5_degradation/` and `eval_output/household/h4_5_degradation/`. |

> **Diary (2026-09-06):** We completed the definitive H4.5 multi-seed rerun. The earlier pilot was useful as a sanity check, but it was not the source of truth because it measured only grid-bill reduction and used a single seed. The final scorecard treats the net-of-wear metric as primary and the grid-bill-only metric as secondary, and also records EFC/cycle-count/capacity-fade per day. The key operational takeaway is that **every regime is net-negative once wear is charged** — short-window arbitrage does not pay for its own battery wear. The expected "no-degradation policy is the hardest cycler" story did not hold in the mechanism data (EFC is flat; disabled is the lowest), so the honest conclusion is about the economics (wear makes arbitrage negative) rather than about one regime cycling more than another. The $1k/$10k cost sweep does not show a robust monotone effect across seeds.
| 🔵 **H4.6** | **Optional extensions** — add a time-aligned retail spot-price pass-through study and provision the isolated TTM gap/weather-residual adapter only after the statistical baselines are complete. | Spot and TTM claims remain separately gated and do not replace the bootstrap/recomposition baselines. |
|  |  |  |  |
| **H4.7** | **Production hardening** — close the sim-to-real gap for household deployment. | **Progress:** (1) ✅ Hard SOC limits implemented in `EnergySimEnv.step()` with validated fractional bounds, warning-based clipping, enforcement opt-out, `SafetyViolation`, and A$0.25 reward shaping; 12 focused environment tests and the full 360-test suite pass. (2) ✅ offline 14-day shadow proxy; (3) ✅ multi-seed PPO/SAC/TD3 training; (4) ✅ shared-wrapper DT/RL evaluation on ten 90-day synthetic windows and the available four-window real-OOD surface. DT achieved +A$3.55/year synthetic and +A$3.70/year real-OOD with zero SOC clips and zero safety penalty. **Remaining:** broader telemetry coverage and formal paired statistical analysis; live shadow mode is unavailable with the current hardware interface. | Hard constraints: no retraining for the fair inference comparison; live shadow remains unavailable. |
|  |  |  |
| **H4.8** | **Cycle-throughput / capacity-fade telemetry** — already implemented in evaluator (`_cycle_metrics_from_logs`, `segment_efc`, `segment_cycles`, `segment_capacity_fade`, `mean_efc_per_day`, etc.). | Use the new per-window cycle metrics to strengthen H4.5 claims with direct mechanism evidence. | ✅ Implemented (eval script + `h4_degradation_study.py` aggregation). |

### H1.5 — Synthetic diverse-household generator (detailed plan)

> **Problem:** one real household cannot provide behavioral diversity
> (occupancy patterns, appliance stocks, solar/battery sizing). Policies
> trained only on it will not generalize. Goal: a controllable corpus of
> synthetic households recomposed from REAL components, validated against
> real statistics.

#### Architecture: statistical recomposition (primary), TTM as auxiliary

Generative LLM/diffusion approaches (TimeGAN, Diffusion-TS) are rejected:
finicky to train, weak control over semantics, no guarantee samples stay
physically consistent. Bootstrap-from-real keeps every sample traceable.

```
synthetic household = archetype(load profile)
                    × season/day-type resampling weights
                    × injected appliance blocks (EV / AC / pool)
                  + residual noise (TTM-imputed or bootstrap)
with roof = f(solar scaling factor), battery = g(capacity, flow)
```

1. **Archetypes** (occupancy/behavior classes, each parameterized from the
   real data's daily-profile clusters):
   - `retiree-low`: flat low load, early peak, minimal evening spike
   - `family-ev`: double peak + 7–14 kWh overnight/evening EV charge,
     random weekdays-only or daily
   - `ac-heavy`: summer afternoon duty-cycled AC blocks (2–5 kW),
     temperature-driven frequency
   - `wfh-daytime`: elevated daytime baseline, midday peaks
   - `shift-worker`: inverted schedule (overnight activity)
2. **Day resampling**: for target (season × weekday/weekend × archetype),
   bootstrap whole days from the real corpus's matching cluster, then scale
   by household-size factor λ ∈ [0.4, 3.0]. Whole-day resampling preserves
   realistic intra-day autocorrelation (row-wise i.i.d. noise destroys it).
3. **Appliance injection**: add stochastic blocks ON TOP of resampled days
   (EV start time ~ N(18h, 45m) truncated, duration from battery-size draw;
   AC duty cycle Markov chain conditioned on hour & season). Injection is
   additive on HouseLoad; never negative-clipped silently.
4. **Solar synthesis**: reuse the real solar shape scaled by installed kW
   (3–15 kW) × orientation derate (0.75–1.0); optionally swap in TTM
   weather-residual variation so different years feel like different weather.
5. **Battery assignment**: capacity ∈ {5, 7, 10, 13.5, 20} kWh, flow ∈
   {3.3, 5, 7} kW — env already parameterizes this.
6. **TTM role (auxiliary, optional)**: `ibm-granite/granite-timeseries-ttm-r2`
   (few-M params, CPU-fine) for (a) plausible imputation of the Feb–Jun 2024
   renovation gap (labeled SYNTHETIC if used in training), (b) weather-driven
   residual generation on top of bootstrapped profiles. TTM is NOT the
   primary generator — it reproduces its context window; it does not invent
   new households.

#### Validation gate (all gates must pass before a synthetic day is accepted)

| Gate | Statistic | Tolerance vs real corpus |
|---|---|---|
| G1 | Daily energy distribution (per archetype×season) | KS test p > 0.05 against matching real cluster |
| G2 | Peak timing histogram (morning/evening modes) | ±1 h mode shift |
| G3 | Ramp-rate distribution (95th pct 5-min ΔkW) | within ±20% |
| G4 | Autocorrelation (lag 1–12 steps) | within ±0.1 |
| G5 | Zero-energy rows | 0 (no fake idle days) |
| G6 | Physical sanity | HouseLoad ≥ 0, SolarGen ≥ 0, no NaN |

Gate failures loop back to resampling/injection parameters, never hand-fixed.

#### Corpus target & surfaces

- 5 archetypes × 4 seasons × 3 battery sizes × 20 seeds ≈ **1,200 episodes**
  (episode = one segment-week; matches AEMO-track corpus scale)
- Splits: train 70% (archetype-balanced), val 15%, test 15% + held-out
  OOD surface = the REAL household segments (never trained on)
- Output: `data/household/synth/<archetype>/<seed>_ep<id>.parquet` +
  `manifest.json` (params per episode for reproducibility)
- CLI: `python3 scripts/build_household_synth_corpus.py` (defaults to 1,200
  seven-day episodes, seed 42, and a 15% real-source OOD holdout)
- The manifest records every generation knob, source date/cluster, gate
  metric, split, battery capacity/flow, and whether TTM was used. Generated
  parquets are env-view-compatible (`SolarBatteryEnv` observes 12 features).

#### Implementation phases

| Step | Deliverable | Test |
|---|---|---|
| ✅ 1 | `src/household_synthetic.py`: day clustering (season×daytype k-means on normalized profiles) | cluster purity > 0.8 on held-out labels |
| ✅ 2 | Resampler + λ-scaling + injection blocks | G1–G6 harness green |
| ✅ 3 | Battery/solar assignment + env-view export | env instantiates per episode, 12-D obs |
| ✅ 4 | Corpus build CLI (`scripts/build_household_synth_corpus.py`) | manifest complete, counts exact |
| ✅ 5 | TTM integration superseded | The in-generator `--use-ttm`/`--ttm-mode` stub was removed (Sep 2026 cleanup); TTM forecasts are now handled by the offline causal sidecar pipeline (H4.2/H4.4, `src/household_forecast.py` + `scripts/run_household_ttm_forecasts.sh`), never inside the generator or simulator. |

#### Risks

- Archetype parameters are guesses until more real households exist — keep
  every knob explicit and versioned in the manifest.
- Over-trusting synthetic diversity: the OOD surface of record stays the
  real household; synthetic is for training breadth only.
- EV/AC injection may dominate small-λ archetypes (appliance block bigger
  than base load) — cap injection at ≤60% of daily energy.

### Quick wins

- ✅ QH1: Ingestion script (`scripts/ingest_household_portal_csv.py` + `src/household_ingest.py`) — normalization to env schema, gap/DST/duplicate/negative-value validation, sha256 manifest (share-safe, privacy-tested). PR `feature/household-modern-data`.
- ⬜ QH2: One-week pilot — blocked on first real portal download; will finalize column hints + units (kW vs kWh) against a real sample (see `docs/household/real_data_protocol.md` "Known format unknowns").

---

## 7. Deprioritized / On Hold (with rationale)

| ID | Task | Rationale |
|---|---|---|
| D1 | Synthetic FCAS + impact combine (Phase 6/7) | v2 diffusion dead end; per-region RRP generator needed first |
| D2 | Full-PPO value-critic fine-tune | Tested — flat/negative on modern v2; GRPO doesn't beat pretrained |
| D3 | Multi-round GRPO self-improvement | Deferred — GRPO doesn't beat pretrained |
| D3 | Long-context DT experiments (de-prioritized) | ctx=2016 feasible but not the binding constraint; data quality is |
| D4 | Offline dataset sensitivity studies (de-prioritized) | 2026 session showed re-composition only +23% FCAS; data ceiling, not mixture |
| D5 | Forecast DT follow-up | Negative result; point forecasts ~0 FCAS corr; contingent on better generator |

---

## 8. Traceability to Existing Artifacts

| Artifact | Status | Notes |
|---|---|---|
| `docs/aemo_research_plan.md` | **STALE** (historical — Option C decision was its endpoint) | Marked stale in this plan |
| `docs/aemo_dt_preferred_policy_plan.md` | **ARCHIVED** (completed — Stage C shipped) | Marked archived; final session 2026-08-23 |
| [Project README](../README.md) | **CURRENT** | Entry point to the paper and both tracks |
| [Manuscript](../paper/manuscript/main.tex) and [provenance](../paper/audit/provenance.tsv) | **CURRENT** | Narrative and numerical sources for the preprint |
| [Website maintenance](website_maintenance.md) | **REFERENCE** | Evidence and publishing checks for `index.html` |
| `docs/FUTURE_PLAN.md` | **THIS FILE** | Living forward plan |

---

## 9. PhD Application Alignment

**Research statement framing:**

> "I built a planner-distilled offline Decision Transformer that beats online RL and real operators on a degradation-aware, market-impact-aware NEM battery dispatch benchmark — with full statistical rigor. The three open problems I propose for PhD research are: (1) closing the sim-to-real gap via settlement-grade backtesting and safety-constrained policies, (2) breaking the behaviour-cloning ceiling for FCAS spike bidding via offline-Q / risk-conditioning / targeted data, and (3) multi-agent coordination of BESS fleets under endogenous market impact."

**Publication pipeline:** Benchmark paper (4.1) → Method paper (4.2) → PhD proposal multi-agent (4.3).

---

## 10. Dependencies & Blockers

| Blocker | Depends on | Mitigation |
|---|---|---|
| Sim-to-real data | AEMO settlement access / operator partner | Public dispatch replay already 80% there; calibration study without settlement still valuable |
| Multi-agent | PettingZoo integration + impact model scaling | Start with 2-agent deterministic game; scale later |
| IQL/CQL impl | New `src/` module (outside autoresearch surface) | Implement in research branch, not constrained loop |
| FCAS-spike dataset | Episode tagging from existing logs | Already have scenario labels; just filter + curate |

---

## 11. Timeline (Indicative)

| Horizon | Focus |
|---|---|
| **0–1 month** | Q1–Q4 quick wins; website + citation block; full_fcas expanded eval; paper drafts |
| **1–3 months** | Settlement backtest (1.1); safety wrapper design (1.2); IQL/CQL impl (2.2); benchmark paper submission |
| **3–6 months** | Safety wrapper implementation + evaluation; spike-risk conditioning (2.3); multi-agent prototype |
| **6–12 months** | Multi-agent NEM paper; sim-to-real pilot if partner secured; PhD thesis chapters |

---

*This plan is the single source of truth for forward work. Update it, don't create new plan files. All prior plan files in `docs/` are now either STALE or ARCHIVED.*
