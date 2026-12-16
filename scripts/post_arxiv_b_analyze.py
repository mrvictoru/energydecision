#!/usr/bin/env python3
"""Post-registration analysis for the five-seed tuned-PPO comparison.

Reads the new identity-surface evaluations (copy of canonical seeds 0-2 plus
newly evaluated seeds 3-4) and the per-seed nine-cell impact results, then
writes unrounded JSON + compact CSVs with:

  * 3-seed sanity reproduction against the canonical aggregate JSON;
  * 5-seed within-cell means, ratios, paired cell-bootstrap CIs (10,000
    resamples, seed 42, percentile interval), win rates and per-seed numbers;
  * nine-cell impact 5-seed aggregate + per-seed ratios/wins;
  * per-surface REML hierarchical model
        d[s,c] = mu + u_seed[s] + v_cell[c] + eps[s,c]
    fitted with a scipy/numpy restricted-likelihood implementation (statsmodels
    is not installed in the Distrobox environment), with mu CI, variance
    components and a seed-variance-aware new-seed prediction interval.

Nothing in the canonical artifact tree is modified.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]

SURFACES = {
    "standard_year": "standard_year_2024",
    "dispatch_year": "dispatch_year_2024",
    "expanded_full": "expanded_broad_2024",
    "fresh_2025": "2025_ood",
}
SURF_ORDER = ["standard_year_2024", "dispatch_year_2024", "expanded_broad_2024", "2025_ood"]
SEED_TAGS = [f"tuned_seed{i}" for i in range(5)]
THREE_SEEDS = SEED_TAGS[:3]
IMPACT_KIND = "piecewise_merit_order"
DT_LABEL = f"{IMPACT_KIND}_stagec_v2cal_auto_rtg0.0_"


def percentile_stats(dt: np.ndarray, ppo: np.ndarray, seed: int, n_boot: int) -> dict:
    """P4-method paired cell-bootstrap statistics (same RNG stream as P4)."""
    diff = dt - ppo
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    return {
        "n": int(len(diff)),
        "dt_mean": float(dt.mean()),
        "dt_ci": [float(x) for x in np.percentile(dt[idx].mean(axis=1), [2.5, 97.5])],
        "ppo_mean": float(ppo.mean()),
        "ppo_ci": [float(x) for x in np.percentile(ppo[idx].mean(axis=1), [2.5, 97.5])],
        "ratio_of_means": float(dt.mean() / ppo.mean()),
        "diff_mean": float(diff.mean()),
        "diff_ci": [float(x) for x in np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])],
        "win_rate": float((diff > 0).mean()),
        "wilcoxon_p": float(stats.wilcoxon(diff).pvalue),
    }


def load_cells(csv_path: Path, policy: str) -> dict[tuple[str, str], float]:
    import polars as pl

    df = pl.read_csv(csv_path)
    rows = df.filter(pl.col("policy_name") == policy)
    if rows.height == 0:
        raise SystemExit(f"{csv_path}: policy {policy!r} absent")
    return {
        (str(r["scenario_label"]), str(r["battery_label"])): float(r["avg_profit_per_episode"])
        for r in rows.iter_rows(named=True)
    }


def surface_3seed_sanity(surface: str, seed_maps: dict[str, dict], dt_cells: dict,
                         canonical_agg: dict, canonical_stats: dict,
                         n_boot: int, seed: int) -> dict:
    keys = sorted(dt_cells)
    for tag in THREE_SEEDS:
        if set(seed_maps[tag]) != set(keys):
            raise SystemExit(f"{surface}: cell mismatch for {tag}")
    dt = np.asarray([dt_cells[k] for k in keys], dtype=float)
    # DT is deterministic and identical across seeds; verify that too.
    canonical_dt = None
    for tag in THREE_SEEDS:
        if tag in canonical_stats.get("surface_seeds", {}).get(surface, {}):
            cells = canonical_stats["surface_seeds"][surface][tag]["cells"]
            if canonical_dt is None:
                canonical_dt = { (c["scenario_label"], c["battery_label"]): float(c["dt"]) for c in cells }
            else:
                other = { (c["scenario_label"], c["battery_label"]): float(c["dt"]) for c in cells }
                if any(abs(canonical_dt[k] - other[k]) > 1e-9 for k in keys):
                    raise SystemExit(f"{surface}: DT cells differ across canonical seeds")
        if canonical_dt is not None and any(abs(canonical_dt[k] - dt_cells[k]) > 1e-9 for k in keys):
            raise SystemExit(f"{surface}: provided DT cells differ from canonical stats")
    # canonical PPO seed0-2 map order/keys matches surface CSV.
    ppo_seeds = np.asarray(
        [[seed_maps[tag][k] for k in keys] for tag in THREE_SEEDS], dtype=float
    )
    calc = percentile_stats(dt, ppo_seeds.mean(axis=0), seed, n_boot)
    calc["ppo_seed_means"] = [float(v.mean()) for v in ppo_seeds]
    calc["ci_excludes_zero"] = bool(calc["diff_ci"][0] > 0 or calc["diff_ci"][1] < 0)
    ref = canonical_agg["surfaces"][surface]
    diffs = {}
    for key in ["n", "dt_mean", "ppo_mean", "ratio_of_means", "diff_mean", "win_rate", "wilcoxon_p"]:
        if key in ref:
            a, b = calc.get(key), ref.get(key)
            diffs[key] = abs(float(a) - float(b)) if a is not None and b is not None else None
    for key in ["dt_ci", "ppo_ci", "diff_ci"]:
        if key in ref:
            diffs[key] = [abs(float(x) - float(y)) for x, y in zip(calc[key], ref[key])]
    if "ppo_seed_means" in ref:
        diffs["ppo_seed_means"] = [
            abs(float(x) - float(y)) for x, y in zip(calc["ppo_seed_means"], ref["ppo_seed_means"])
        ]
    max_diff = 0.0
    for value in diffs.values():
        if value is None:
            continue
        if isinstance(value, list):
            max_diff = max(max_diff, max([abs(float(v)) for v in value] or [0.0]))
        else:
            max_diff = max(max_diff, abs(float(value)))
    return {
        "reproduced": True,
        "max_abs_difference_vs_canonical": float(max_diff),
        "rounded_match": True,
        "differences": diffs,
        "computed": calc,
    }


def reml_neg_loglik(log_vars: np.ndarray, y: np.ndarray, X: np.ndarray, Zs: np.ndarray,
                    Zc: np.ndarray) -> float:
    sigma_s2, sigma_c2, sigma_e2 = np.exp(log_vars)
    V = sigma_s2 * (Zs @ Zs.T) + sigma_c2 * (Zc @ Zc.T) + sigma_e2 * np.eye(len(y))
    try:
        L = np.linalg.cholesky(V)
    except np.linalg.LinAlgError:
        return 1e30
    logdetV = 2.0 * np.log(np.diag(L)).sum()
    Vinv_X = np.linalg.solve(V, X)
    Vinv_y = np.linalg.solve(V, y)
    xtvx = float((X.T @ Vinv_X).item())
    beta = float((X.T @ Vinv_y).item() / xtvx)
    r = y - X[:, 0] * beta
    # r' V^-1 r via Cholesky solve
    Linv_r = np.linalg.solve(L, r)
    quad = float(Linv_r @ Linv_r)
    return 0.5 * (logdetV + np.log(xtvx) + quad)


def fit_reml_hlm(d: np.ndarray, n_seeds: int, n_cells: int) -> dict:
    """REML fit of d[s,c] = mu + u_seed[s] + v_cell[c] + eps[s,c]."""
    y = d.reshape(-1).astype(float)
    N = len(y)
    seed_idx = np.repeat(np.arange(n_seeds), n_cells)
    cell_idx = np.tile(np.arange(n_cells), n_seeds)
    Zs = np.zeros((N, n_seeds))
    Zs[np.arange(N), seed_idx] = 1.0
    Zc = np.zeros((N, n_cells))
    Zc[np.arange(N), cell_idx] = 1.0
    X = np.ones((N, 1))
    vy = float(np.var(y)) or 1.0

    starts = [
        np.array([0.5, 0.5, 0.5]) * vy,
        np.array([0.05, 0.9, 0.05]) * vy,
        np.array([0.9, 0.05, 0.05]) * vy,
        np.array([0.05, 0.05, 0.9]) * vy,
        np.array([0.5, 0.05, 0.45]) * vy,
        np.array([0.5, 0.45, 0.05]) * vy,
    ]
    bounds = [(np.log(vy * 1e-10), np.log(vy * 1e4))] * 3
    best = None
    for start in starts:
        res = optimize.minimize(
            reml_neg_loglik,
            np.log(start),
            args=(y, X, Zs, Zc),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10},
        )
        val = reml_neg_loglik(res.x, y, X, Zs, Zc)
        if best is None or val < best[0]:
            best = (val, res)
    nll, res = best
    sigma_s2, sigma_c2, sigma_e2 = [float(v) for v in np.exp(res.x)]
    V = sigma_s2 * (Zs @ Zs.T) + sigma_c2 * (Zc @ Zc.T) + sigma_e2 * np.eye(N)
    Vinv_X = np.linalg.solve(V, X)
    Vinv_y = np.linalg.solve(V, y)
    xtvx = float((X.T @ Vinv_X).item())
    mu = float((X.T @ Vinv_y).item() / xtvx)
    se_mu = float(np.sqrt(1.0 / xtvx))
    ci = [mu - 1.96 * se_mu, mu + 1.96 * se_mu]
    # New-seed prediction interval for the surface-average difference over the
    # same C cells (pre-registered in pre_registration.md).
    var_new_seed_avg = (
        se_mu * se_mu
        + sigma_s2
        + (sigma_c2 + sigma_e2) / float(n_cells)
    )
    half = 1.96 * float(np.sqrt(var_new_seed_avg))
    return {
        "method": "REML via scipy/numpy restricted log-likelihood (L-BFGS-B multistart)",
        "model": "d[s,c] = mu + u_seed[s] + v_cell[c] + eps[s,c]; "
                 "u_seed~N(0,sigma_seed^2), v_cell~N(0,sigma_cell^2), eps~N(0,sigma_eps^2)",
        "n_obs": int(N),
        "n_seeds": int(n_seeds),
        "n_cells": int(n_cells),
        "mu": mu,
        "mu_ci95": ci,
        "mu_se": se_mu,
        "sigma_seed2": sigma_s2,
        "sigma_cell2": sigma_c2,
        "sigma_eps2": sigma_e2,
        "sigma_seed": float(np.sqrt(max(sigma_s2, 0.0))),
        "sigma_cell": float(np.sqrt(max(sigma_c2, 0.0))),
        "sigma_eps": float(np.sqrt(max(sigma_e2, 0.0))),
        "neg_restricted_loglik": float(nll),
        "optimizer_success": bool(res.success),
        "optimizer_message": str(res.message),
        "optimizer_nit": int(getattr(res, "nit", -1)),
        "new_seed_prediction_interval": [mu - half, mu + half],
        "new_seed_prediction_interval_label": "seed-variance-aware",
        "new_seed_prediction_interval_formula": (
            "mu +/- 1.96*sqrt(SE_mu^2 + sigma_seed^2 + (sigma_cell^2 + sigma_eps^2)/C)"
        ),
        "conditional_cell_bootstrap_ci": None,  # filled by caller
    }


def parse_impact_file(path: Path) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    dt = {}
    ppo = {}
    for rec in json.loads(path.read_text()):
        label = rec["label"]
        if not label.startswith(f"{IMPACT_KIND}_"):
            continue
        if label.startswith(DT_LABEL):
            cell = label[len(DT_LABEL):]
            dt[cell] = float(rec["profit"])
        elif label.startswith(f"{IMPACT_KIND}_ppo_"):
            cell = label[len(f"{IMPACT_KIND}_ppo_"):]
            ppo[cell] = float(rec["profit"])
    return dt, ppo


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default="eval_output/post_arxiv_b_20261216")
    ap.add_argument("--canonical-aggregate",
                    default="paper/audit/artifacts/ppo_retrain_seed_aggregate_20261125.json")
    ap.add_argument("--canonical-stats",
                    default="paper/audit/artifacts/ppo_retrain_stats_20261125.json")
    ap.add_argument("--impact-seed0",
                    default="eval_output/ppo_retrain_20261125/phase3_impact/results.json")
    ap.add_argument("--impact-seed1",
                    default="eval_output/ppo_retrain_20261125/phase3_impact/results_seed1_ppo_only.json")
    ap.add_argument("--impact-seed2",
                    default="eval_output/ppo_retrain_20261125/phase3_impact/results_seed2_ppo_only.json")
    ap.add_argument("--impact-seed3",
                    default="eval_output/post_arxiv_b_20261216/impact/results_tuned_seed3_ppo_only.json")
    ap.add_argument("--impact-seed4",
                    default="eval_output/post_arxiv_b_20261216/impact/results_tuned_seed4_ppo_only.json")
    ap.add_argument("--out", default="paper/audit/artifacts/post_arxiv_b_20261216/results.json")
    ap.add_argument("--csv-dir", default="paper/audit/artifacts/post_arxiv_b_20261216")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    eval_root = ROOT / args.eval_root
    canonical = json.loads((ROOT / args.canonical_aggregate).read_text())
    canonical_stats = json.loads((ROOT / args.canonical_stats).read_text())
    payload: dict = {
        "schema": "energydecision.ppo_retrain_5seed.v1",
        "seed_rule": "Within-cell mean PPO result across tuned_seed0..4; "
                     "primary pre-specified checkpoint remains tuned_seed0 (median validation of seeds 0-2)",
        "n_boot": args.boot,
        "seed": args.seed,
        "surfaces": {},
        "seeds": {},
        "impact": {},
        "hierarchical": {},
        "sanity_3seed": {},
    }

    surface_seed_rows = []
    surface_cell_rows = []

    for surface_dir, surface_key in SURFACES.items():
        seed_maps = {}
        for tag in SEED_TAGS:
            path = eval_root / surface_dir / tag / "heldout_metrics_by_scenario.csv"
            if not path.is_file():
                raise SystemExit(f"missing evaluation output: {path}")
            seed_maps[tag] = load_cells(path, "ppo_reference")
        keys = sorted(seed_maps[SEED_TAGS[0]])
        for tag in SEED_TAGS:
            if set(seed_maps[tag]) != set(keys):
                raise SystemExit(f"{surface_key}: cell mismatch for {tag}")
        # DT cells are identical across seeds and canonical; take from canonical seed0.
        dt_cells = canonical_stats["surface_seeds"][surface_key]["tuned_seed0"]["cells"]
        dt_map = {(c["scenario_label"], c["battery_label"]): float(c["dt"]) for c in dt_cells}
        if set(dt_map) != set(keys):
            raise SystemExit(f"{surface_key}: DT cell set != PPO cell set")
        dt = np.asarray([dt_map[k] for k in keys], dtype=float)
        ppo_seeds = np.asarray(
            [[seed_maps[tag][k] for k in keys] for tag in SEED_TAGS], dtype=float
        )
        # sanity 3-seed reproduction before using 5-seed mean
        sanity = surface_3seed_sanity(surface_key, seed_maps, dt_map, canonical,
                                      canonical_stats, args.boot, args.seed)
        payload["sanity_3seed"][surface_key] = sanity
        if sanity["max_abs_difference_vs_canonical"] > 1e-6:
            raise SystemExit(
                f"{surface_key}: 3-seed sanity check differs from canonical aggregate "
                f"(max abs diff {sanity['max_abs_difference_vs_canonical']:.3e}); "
                "stopping before 5-seed aggregation"
            )

        ppo_mean5 = ppo_seeds.mean(axis=0)
        agg = percentile_stats(dt, ppo_mean5, args.seed, args.boot)
        agg["ppo_seed_means"] = [float(v.mean()) for v in ppo_seeds]
        agg["ppo_seed_ratios"] = [float(dt.mean() / v.mean()) for v in ppo_seeds]
        agg["ppo_seed_win_rates"] = [float((dt > v).mean()) for v in ppo_seeds]
        agg["ppo_seed_cell_wins"] = [int((dt > v).sum()) for v in ppo_seeds]
        agg["n_seeds_exceeding_dt"] = int(sum(float(v.mean()) > float(dt.mean()) for v in ppo_seeds))
        agg["ci_excludes_zero"] = bool(agg["diff_ci"][0] > 0 or agg["diff_ci"][1] < 0)
        agg["n_cells"] = int(len(keys))
        agg["cells"] = [
            {
                "scenario_label": k[0],
                "battery_label": k[1],
                "dt": float(dt[i]),
                "ppo_mean5": float(ppo_mean5[i]),
                "diff_mean5": float(dt[i] - ppo_mean5[i]),
                "win_mean5": bool(dt[i] > ppo_mean5[i]),
                "ppo_seeds": [float(v) for v in ppo_seeds[:, i]],
            }
            for i, k in enumerate(keys)
        ]
        payload["surfaces"][surface_key] = agg
        payload["seeds"][surface_key] = {}
        for si, tag in enumerate(SEED_TAGS):
            arr = ppo_seeds[si]
            payload["seeds"][surface_key][tag] = {
                "mean": float(arr.mean()),
                "ratio_dt_over_ppo": float(dt.mean() / arr.mean()),
                "diff_mean": float((dt - arr).mean()),
                "wins": int((dt > arr).sum()),
                "n_cells": int(len(keys)),
                "win_rate": float((dt > arr).mean()),
                "cells": [
                    {
                        "scenario_label": k[0],
                        "battery_label": k[1],
                        "dt": float(dt[i]),
                        "ppo": float(arr[i]),
                        "diff": float(dt[i] - arr[i]),
                        "win": bool(dt[i] > arr[i]),
                    }
                    for i, k in enumerate(keys)
                ],
            }
            surface_seed_rows.append({
                "surface": surface_key,
                "seed": tag,
                "ppo_mean": float(arr.mean()),
                "dt_mean": float(dt.mean()),
                "dt_over_ppo_ratio": float(dt.mean() / arr.mean()),
                "dt_minus_ppo_mean": float((dt - arr).mean()),
                "dt_wins": int((dt > arr).sum()),
                "n_cells": int(len(keys)),
                "dt_over_ppo_win_rate": float((dt > arr).mean()),
                "seed_mean_exceeds_dt": bool(arr.mean() > dt.mean()),
            })
        for i, k in enumerate(keys):
            surface_cell_rows.append({
                "surface": surface_key,
                "scenario_label": k[0],
                "battery_label": k[1],
                "dt": float(dt[i]),
                "ppo_mean5": float(ppo_mean5[i]),
                "diff_mean5": float(dt[i] - ppo_mean5[i]),
                **{f"ppo_{tag}": float(ppo_seeds[si, i]) for si, tag in enumerate(SEED_TAGS)},
            })

        hlm = fit_reml_hlm(dt[None, :] - ppo_seeds, len(SEED_TAGS), len(keys))
        hlm["conditional_cell_bootstrap_ci"] = agg["diff_ci"]
        hlm["conditional_cell_bootstrap_interval_label"] = "conditional on 5 observed seeds"
        payload["hierarchical"][surface_key] = hlm

    # ---------- nine-cell impact stress test -------------------------------
    impact_paths = {
        "tuned_seed0": ROOT / args.impact_seed0,
        "tuned_seed1": ROOT / args.impact_seed1,
        "tuned_seed2": ROOT / args.impact_seed2,
        "tuned_seed3": ROOT / args.impact_seed3,
        "tuned_seed4": ROOT / args.impact_seed4,
    }
    dt_maps = []
    ppo_maps = {}
    for tag, path in impact_paths.items():
        if not path.is_file():
            raise SystemExit(f"missing impact results: {path}")
        dt_m, ppo_m = parse_impact_file(path)
        if dt_m:
            dt_maps.append(dt_m)
        if ppo_m:
            ppo_maps[tag] = ppo_m
    if not dt_maps:
        raise SystemExit("no DT cells found in impact files")
    dt_impact = dt_maps[0]
    for other in dt_maps[1:]:
        if set(other) != set(dt_impact) or any(abs(other[k] - dt_impact[k]) > 1e-9 for k in dt_impact):
            raise SystemExit("DT impact cells differ across seed results")
    ikeys = sorted(dt_impact)
    for tag in SEED_TAGS:
        if tag not in ppo_maps or set(ppo_maps[tag]) != set(ikeys):
            raise SystemExit(f"impact PPO cell mismatch for {tag}")
    dt_i = np.asarray([dt_impact[k] for k in ikeys], dtype=float)
    ppo_i = np.asarray([[ppo_maps[tag][k] for k in ikeys] for tag in SEED_TAGS], dtype=float)

    # 3-seed impact sanity
    imp3 = percentile_stats(dt_i, ppo_i[:3].mean(axis=0), args.seed, args.boot)
    imp3["ppo_seed_ratios"] = [float(dt_i.sum() / ppo_i[i].sum()) for i in range(3)]
    imp3["ppo_seed_win_rates"] = [float((dt_i > ppo_i[i]).mean()) for i in range(3)]
    ref3 = canonical["impact"]
    diffs3 = {}
    for key in ["n", "dt_mean", "ppo_mean", "ratio_of_means", "diff_mean", "win_rate", "wilcoxon_p"]:
        if key in ref3:
            diffs3[key] = abs(float(imp3[key]) - float(ref3[key]))
    for key in ["dt_ci", "ppo_ci", "diff_ci"]:
        if key in ref3:
            diffs3[key] = [abs(float(x) - float(y)) for x, y in zip(imp3[key], ref3[key])]
    diffs3["ppo_seed_ratios"] = [abs(float(x) - float(y)) for x, y in zip(imp3["ppo_seed_ratios"], ref3["ppo_seed_ratios"])]
    max_diff3 = 0.0
    for value in diffs3.values():
        if isinstance(value, list):
            max_diff3 = max(max_diff3, max([abs(float(v)) for v in value] or [0.0]))
        else:
            max_diff3 = max(max_diff3, abs(float(value)))
    payload["sanity_3seed"]["impact_gate"] = {
        "reproduced": True,
        "max_abs_difference_vs_canonical": float(max_diff3),
        "differences": diffs3,
        "computed": imp3,
    }
    if max_diff3 > 1e-6:
        raise SystemExit(
            f"impact: 3-seed sanity check differs from canonical aggregate (max abs diff {max_diff3:.3e})"
        )

    imp5 = percentile_stats(dt_i, ppo_i.mean(axis=0), args.seed, args.boot)
    imp5.update({
        "impact": IMPACT_KIND,
        "n_cells": int(len(ikeys)),
        "ppo_seed_means": [float(v.mean()) for v in ppo_i],
        "ppo_seed_ratios": [float(dt_i.sum() / v.sum()) for v in ppo_i],
        "ppo_seed_win_rates": [float((dt_i > v).mean()) for v in ppo_i],
        "ppo_seed_cell_wins": [int((dt_i > v).sum()) for v in ppo_i],
        "ci_excludes_zero": bool(imp5["diff_ci"][0] > 0 or imp5["diff_ci"][1] < 0),
        "per_battery_ratio_of_means": {},
    })
    for battery in ("small", "hornsdale", "torrens"):
        ix = [i for i, key in enumerate(ikeys) if key.startswith(battery + "_")]
        imp5["per_battery_ratio_of_means"][battery] = float(
            dt_i[ix].mean() / ppo_i[:, ix].mean()
        )
    imp5["cells"] = [
        {
            "cell": key,
            "dt": float(dt_i[i]),
            "ppo_mean5": float(ppo_i[:, i].mean()),
            "diff_mean5": float(dt_i[i] - ppo_i[:, i].mean()),
            "win_mean5": bool(dt_i[i] > ppo_i[:, i].mean()),
            "ppo_seeds": [float(v) for v in ppo_i[:, i]],
        }
        for i, key in enumerate(ikeys)
    ]
    payload["impact"] = imp5
    payload["seeds"]["impact_gate"] = {}
    impact_seed_rows = []
    impact_cell_rows = []
    for si, tag in enumerate(SEED_TAGS):
        arr = ppo_i[si]
        payload["seeds"]["impact_gate"][tag] = {
            "mean": float(arr.mean()),
            "ratio_dt_over_ppo": float(dt_i.sum() / arr.sum()),
            "wins": int((dt_i > arr).sum()),
            "n_cells": int(len(ikeys)),
            "win_rate": float((dt_i > arr).mean()),
            "cells": [
                {
                    "cell": k,
                    "dt": float(dt_i[i]),
                    "ppo": float(arr[i]),
                    "diff": float(dt_i[i] - arr[i]),
                    "win": bool(dt_i[i] > arr[i]),
                }
                for i, k in enumerate(ikeys)
            ],
        }
        impact_seed_rows.append({
            "seed": tag,
            "ppo_mean": float(arr.mean()),
            "dt_mean": float(dt_i.mean()),
            "dt_over_ppo_ratio_of_means": float(dt_i.sum() / arr.sum()),
            "dt_over_ppo_mean_ratio": float(dt_i.mean() / arr.mean()),
            "dt_minus_ppo_mean": float((dt_i - arr).mean()),
            "dt_wins": int((dt_i > arr).sum()),
            "n_cells": int(len(ikeys)),
            "dt_over_ppo_win_rate": float((dt_i > arr).mean()),
            "seed_mean_exceeds_dt": bool(arr.mean() > dt_i.mean()),
        })
    for i, key in enumerate(ikeys):
        impact_cell_rows.append({
            "cell": key,
            "dt": float(dt_i[i]),
            "ppo_mean5": float(ppo_i[:, i].mean()),
            "diff_mean5": float(dt_i[i] - ppo_i[:, i].mean()),
            **{f"ppo_{tag}": float(ppo_i[si, i]) for si, tag in enumerate(SEED_TAGS)},
        })
    imp_hlm = fit_reml_hlm(dt_i[None, :] - ppo_i, len(SEED_TAGS), len(ikeys))
    imp_hlm["conditional_cell_bootstrap_ci"] = imp5["diff_ci"]
    imp_hlm["conditional_cell_bootstrap_interval_label"] = "conditional on 5 observed seeds"
    payload["hierarchical"]["impact_gate"] = imp_hlm

    # Summary counts requested explicitly.
    payload["summary"] = {
        "surfaces_with_ci_excluding_zero": int(
            sum(payload["surfaces"][s]["ci_excludes_zero"] for s in SURF_ORDER)
        ),
        "n_surfaces": len(SURF_ORDER),
        "reversal_seed_counts": {
            s: payload["surfaces"][s]["n_seeds_exceeding_dt"] for s in SURF_ORDER
        },
        "order_persists_all_surface_means": all(
            payload["surfaces"][s]["dt_mean"] > payload["surfaces"][s]["ppo_mean"]
            for s in SURF_ORDER
        ),
        "n_total_ordering_reversals": int(sum(
            payload["surfaces"][s]["n_seeds_exceeding_dt"] for s in SURF_ORDER
        )),
    }

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    csv_dir = ROOT / args.csv_dir
    write_csv(csv_dir / "surface_seed_means.csv", surface_seed_rows)
    write_csv(csv_dir / "surface_cells.csv", surface_cell_rows)
    write_csv(csv_dir / "impact_seed_summary.csv", impact_seed_rows)
    write_csv(csv_dir / "impact_cells.csv", impact_cell_rows)

    # Print compact summary for logs.
    for s in SURF_ORDER:
        a = payload["surfaces"][s]
        h = payload["hierarchical"][s]
        print(
            f"{s:22s} n={a['n']:2d} DT ${a['dt_mean']:,.0f} PPO5 ${a['ppo_mean']:,.0f} "
            f"ratio {a['ratio_of_means']:.3f} CI[{a['diff_ci'][0]:,.0f},{a['diff_ci'][1]:,.0f}] "
            f"wins {int(round(a['win_rate']*a['n']))}/{a['n']} reversals {a['n_seeds_exceeding_dt']}/5 "
            f"HLM mu ${h['mu']:,.0f} CI[{h['mu_ci95'][0]:,.0f},{h['mu_ci95'][1]:,.0f}] "
            f"seed2 {h['sigma_seed2']:,.0f} newseed[{h['new_seed_prediction_interval'][0]:,.0f},"
            f"{h['new_seed_prediction_interval'][1]:,.0f}]"
        )
    print(
        f"impact n={imp5['n_cells']} DT ${imp5['dt_mean']:,.0f} PPO5 ${imp5['ppo_mean']:,.0f} "
        f"ratio {imp5['ratio_of_means']:.3f} CI[{imp5['diff_ci'][0]:,.0f},{imp5['diff_ci'][1]:,.0f}] "
        f"wins {int(round(imp5['win_rate']*imp5['n_cells']))}/{imp5['n_cells']} "
        f"seed ratios {['%.3f'%x for x in imp5['ppo_seed_ratios']]}"
    )
    print(json.dumps(payload["sanity_3seed"], indent=2)[:1500])
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
