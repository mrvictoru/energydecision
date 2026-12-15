#!/usr/bin/env python3
"""Paired statistics for the expanded-surface protocol comparison.

Compares the shipped DT and the three tuned PPO seeds (0/1/2) on the same
30-scenario expanded broad-2024 manifest under:
  * canonical full_fcas (9-D envelope) -- existing shipped artifacts;
  * fresh multi_market (3-D envelope) -- outputs produced by
    scripts/autoresearch_evaluator.py with post_arxiv_a_make_eval_configs.py.

For every protocol x policy it reads heldout_metrics_by_scenario.csv, computes
cell means, paired DT-PPO differences, 10k cell-bootstrap 95% CIs, per-seed
ordering, cell wins, and cluster-sensitive bootstrap CIs.  It also writes the
flush unrounded and rounded means required by the reporting contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("tuned_seed0", "tuned_seed1", "tuned_seed2")


def load_cells(directory: Path, policy: str) -> dict[tuple[str, str], dict]:
    path = directory / "heldout_metrics_by_scenario.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    df = pl.read_csv(path).filter(pl.col("policy_name") == policy)
    if df.height == 0:
        raise SystemExit(f"{directory}: policy {policy} missing")
    out = {}
    for row in df.iter_rows(named=True):
        key = (str(row["scenario_label"]), str(row["battery_label"]))
        out[key] = row
    return out


def _bootstrap(values: np.ndarray, n_boot: int, seed: int):
    vals = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def surface_stats(dt: dict, ppo: dict, *, n_boot: int, seed: int) -> dict:
    keys = sorted(set(dt) & set(ppo))
    if not keys or set(dt) != set(ppo):
        raise SystemExit("cell key mismatch between DT and PPO")
    dt_vals = np.array([dt[k]["avg_profit_per_episode"] for k in keys], dtype=float)
    ppo_vals = np.array([ppo[k]["avg_profit_per_episode"] for k in keys], dtype=float)
    diffs = dt_vals - ppo_vals
    lo, hi = _bootstrap(diffs, n_boot, seed)
    nonzero = diffs[diffs != 0]
    wp = None
    if nonzero.size >= 1 and not np.all(nonzero == nonzero[0]):
        try:
            wp = float(stats.wilcoxon(diffs).pvalue)
        except ValueError:
            wp = None
    by_region: dict[str, list[float]] = {}
    for k, diff in zip(keys, diffs):
        region = k[0].split("_")[0].upper()
        by_region.setdefault(region, []).append(float(diff))
    region_means = {r: float(np.mean(v)) for r, v in by_region.items()}
    regions = list(region_means)
    rng = np.random.default_rng(seed + 2)
    draws = np.array([
        np.mean([region_means[regions[i]] for i in rng.integers(0, len(regions), len(regions))])
        for _ in range(n_boot)
    ])
    return {
        "n_cells": len(keys),
        "dt_mean_unrounded": float(dt_vals.mean()),
        "dt_mean_rounded": round(float(dt_vals.mean())),
        "ppo_mean_unrounded": float(ppo_vals.mean()),
        "ppo_mean_rounded": round(float(ppo_vals.mean())),
        "ratio_of_means": float(dt_vals.mean() / ppo_vals.mean()),
        "diff_mean_unrounded": float(diffs.mean()),
        "diff_mean_rounded": round(float(diffs.mean())),
        "diff_ci_95": [float(lo), float(hi)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "cell_wins_dt": int((diffs > 0).sum()),
        "cell_win_rate": float((diffs > 0).mean()),
        "wilcoxon_p": wp,
        "region_cluster_ci_95": [
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        ],
        "cells": [
            {
                "scenario": k[0],
                "battery": k[1],
                "dt": float(dt[k]["avg_profit_per_episode"]),
                "ppo": float(ppo[k]["avg_profit_per_episode"]),
                "diff": float(dt[k]["avg_profit_per_episode"] - ppo[k]["avg_profit_per_episode"]),
                "dt_win": bool(dt[k]["avg_profit_per_episode"] > ppo[k]["avg_profit_per_episode"]),
            }
            for k in keys
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-fcas-dt-dir", required=True)
    ap.add_argument("--full-fcas-ppo-root", required=True)
    ap.add_argument("--multi-market-dt-dir", required=True)
    ap.add_argument("--multi-market-ppo-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    payload = {
        "schema": "energydecision.post_arxiv_a_expanded_compare.v1",
        "n_boot": args.boot,
        "bootstrap_seed": args.seed,
        "protocols": {},
    }
    roots = {
        "full_fcas": (Path(args.full_fcas_dt_dir), Path(args.full_fcas_ppo_root)),
        "multi_market": (Path(args.multi_market_dt_dir), Path(args.multi_market_ppo_root)),
    }
    for protocol, (dt_dir, ppo_root) in roots.items():
        dt_cells = load_cells(dt_dir, "candidate_dt")
        # For full_fcas PPO dirs are <root>/tuned_seedX; for multi_market
        # the PPO root is also expected to contain tuned_seedX subdirectories.
        ppo_dirs = {tag: ppo_root / tag for tag in SEEDS}
        missing = [str(p) for p in ppo_dirs.values() if not (p / "heldout_metrics_by_scenario.csv").is_file()]
        if missing:
            raise SystemExit(f"{protocol}: missing PPO dirs: {missing[:3]}")
        ppo_cells = {tag: load_cells(d, "ppo_reference") for tag, d in ppo_dirs.items()}
        # Within-cell seed mean.
        keys = sorted(dt_cells)
        for tag in SEEDS:
            if sorted(ppo_cells[tag]) != keys:
                raise SystemExit(f"{protocol}/{tag}: PPO cell key mismatch")
        mean_ppo = {
            k: {
                "scenario_label": k[0],
                "battery_label": k[1],
                "avg_profit_per_episode": float(np.mean([
                    ppo_cells[tag][k]["avg_profit_per_episode"] for tag in SEEDS
                ])),
            }
            for k in keys
        }
        per_seed = {}
        for tag in SEEDS:
            stats_s = surface_stats(dt_cells, ppo_cells[tag], n_boot=args.boot, seed=args.seed)
            stats_s["ppo_seed_tag"] = tag
            stats_s["ppo_mean_unrounded"] = float(np.mean(
                [ppo_cells[tag][k]["avg_profit_per_episode"] for k in keys]
            ))
            stats_s["ratio_of_means"] = float(
                np.mean([dt_cells[k]["avg_profit_per_episode"] for k in keys])
                / stats_s["ppo_mean_unrounded"]
            )
            per_seed[tag] = stats_s
        payload["protocols"][protocol] = {
            "dt_dir": str(dt_dir),
            "ppo_dirs": {tag: str(d) for tag, d in ppo_dirs.items()},
            "dt_mean_unrounded": float(np.mean([
                dt_cells[k]["avg_profit_per_episode"] for k in keys
            ])),
            "dt_mean_rounded": round(float(np.mean([
                dt_cells[k]["avg_profit_per_episode"] for k in keys
            ]))),
            "ppo_seed_mean_unrounded": float(np.mean([
                mean_ppo[k]["avg_profit_per_episode"] for k in keys
            ])),
            "ppo_seed_mean_rounded": round(float(np.mean([
                mean_ppo[k]["avg_profit_per_episode"] for k in keys
            ]))),
            "ppo_seed_means_unrounded": {
                tag: float(np.mean([ppo_cells[tag][k]["avg_profit_per_episode"] for k in keys]))
                for tag in SEEDS
            },
            "aggregate_vs_seed_mean": surface_stats(
                dt_cells, mean_ppo, n_boot=args.boot, seed=args.seed
            ),
            "per_seed": per_seed,
        }

    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    for protocol, row in payload["protocols"].items():
        agg = row["aggregate_vs_seed_mean"]
        print(
            f"{protocol:13s}: n={agg['n_cells']} DT ${agg['dt_mean_unrounded']:,.2f} "
            f"PPO(seed mean) ${agg['ppo_mean_unrounded']:,.2f} "
            f"ratio={agg['ratio_of_means']:.3f} diff=${agg['diff_mean_unrounded']:,.2f} "
            f"CI[{agg['diff_ci_95'][0]:,.2f},{agg['diff_ci_95'][1]:,.2f}] "
            f"wins={agg['cell_wins_dt']}/{agg['n_cells']}"
        )
        for tag, s in row["per_seed"].items():
            print(
                f"  {tag}: DT ${row['dt_mean_unrounded']:,.2f} "
                f"PPO ${s['ppo_mean_unrounded']:,.2f} ratio={s['ratio_of_means']:.3f} "
                f"wins={s['cell_wins_dt']}/{s['n_cells']}"
            )
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
