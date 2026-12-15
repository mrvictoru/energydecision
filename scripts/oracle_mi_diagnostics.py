#!/usr/bin/env python3
"""Diagnose and re-run Oracle_MI on the nine-cell market-impact stress test.

For each (scenario, battery) cell this records:
  * the price-taking Oracle_PT LP profit (no degradation) as the ceiling;
  * the legacy Oracle_MI profit from the frozen canonical results file;
  * the corrected direct-map solve_mi result with convergence diagnostics
    (converged flag, iterations, max price residual, endpoint clipping rate,
    full profit history);
  * supply-curve granularity and clipping diagnostics (points per interval,
    unique cost tiers, max adjacent tier gap, monotonicity, demand range).

The script is shardable/resumable and never writes to canonical result files.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

CANONICAL_RESULTS = ROOT / "eval_output" / "phase3_impact" / "results.json"


def prepare_scenarios(cache_dir: Path) -> dict[str, dict[str, Any]]:
    import phase3_impact_eval as p3

    cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, Any]] = {}
    for label, region, start_str, end_str in p3.SCENARIOS:
        cache_file = cache_dir / f"{label}.pkl"
        if cache_file.exists():
            with cache_file.open("rb") as fh:
                out[label] = pickle.load(fh)
            print(f"scenario {label}: cache hit")
            continue
        start = datetime.strptime(start_str, "%Y-%m-%d")
        end = datetime.strptime(end_str, "%Y-%m-%d")
        processed = p3.fetch_scenario(region, start, end)
        curves, depth = p3.build_market_data(region, start, end, processed)
        entry = dict(
            processed=processed,
            curves=curves,
            depth=depth,
            region=region,
            start=start,
            end=end,
        )
        with cache_file.open("wb") as fh:
            pickle.dump(entry, fh)
        out[label] = entry
    return out


def supply_curve_diagnostics(curves: pl.DataFrame, processed: pl.DataFrame) -> dict[str, Any]:
    points_per_interval: list[int] = []
    costs_by_ts: dict[int, np.ndarray] = {}
    cum_by_ts: dict[int, np.ndarray] = {}
    unique_costs: set[float] = set()
    monotonic_cost_violations = 0
    monotonic_cum_violations = 0
    max_adjacent_cost_gap = 0.0
    max_cum_step = 0.0
    for row in curves.group_by("SETTLEMENTDATE", maintain_order=True).agg(
        [pl.col("MARGINAL_COST"), pl.col("CUMULATIVE_MW")]
    ).iter_rows(named=True):
        ts = int(row["SETTLEMENTDATE"].timestamp())
        costs = np.asarray(row["MARGINAL_COST"], dtype=float)
        cum = np.asarray(row["CUMULATIVE_MW"], dtype=float)
        points_per_interval.append(int(costs.size))
        costs_by_ts[ts] = costs
        cum_by_ts[ts] = cum
        unique_costs.update(float(c) for c in costs)
        if costs.size > 1:
            if np.any(np.diff(costs) < -1e-9):
                monotonic_cost_violations += 1
            max_adjacent_cost_gap = max(max_adjacent_cost_gap, float(np.max(np.diff(costs))))
        if cum.size > 1:
            if np.any(np.diff(cum) < -1e-9):
                monotonic_cum_violations += 1
            max_cum_step = max(max_cum_step, float(np.max(np.diff(cum))))

    demand = processed["TOTALDEMAND"].to_numpy().astype(float)
    ts_list = [int(dt.timestamp()) for dt in processed["SETTLEMENTDATE"]]
    below = above = missing = 0
    for t, ts in enumerate(ts_list):
        cum = cum_by_ts.get(ts)
        if cum is None or cum.size == 0:
            missing += 1
            continue
        if demand[t] <= cum[0]:
            below += 1
        elif demand[t] >= cum[-1]:
            above += 1
    n = max(1, len(ts_list))
    return {
        "n_curve_intervals_total": len(points_per_interval),
        "points_per_interval_min": int(min(points_per_interval)) if points_per_interval else None,
        "points_per_interval_mean": (
            float(np.mean(points_per_interval)) if points_per_interval else None
        ),
        "points_per_interval_max": int(max(points_per_interval)) if points_per_interval else None,
        "unique_cost_tiers": sorted(unique_costs),
        "n_unique_cost_tiers": len(unique_costs),
        "max_adjacent_cost_gap": max_adjacent_cost_gap,
        "max_cumulative_mw_step": max_cum_step,
        "monotonic_cost_violations": monotonic_cost_violations,
        "monotonic_cum_violations": monotonic_cum_violations,
        "demand_below_curve_min_rate": below / n,
        "demand_above_curve_max_rate": above / n,
        "missing_curve_intervals": missing,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scenario-cache", default="/tmp/scenario_cache")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--price-tol", type=float, default=1e-3)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only-scenario", action="append", default=[])
    ap.add_argument("--only-battery", action="append", default=[])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if str(out_dir.resolve()).startswith(str((ROOT / "eval_output" / "phase3_impact").resolve())):
        raise SystemExit("refusing to write into canonical eval_output/phase3_impact")
    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)

    scenario_data = prepare_scenarios(Path(args.scenario_cache))
    import phase3_impact_eval as p3
    from aemo_oracle_algo import AEMOOracleSolver

    legacy: dict[str, float] = {}
    if CANONICAL_RESULTS.is_file():
        for rec in json.loads(CANONICAL_RESULTS.read_text()):
            legacy[rec["label"]] = float(rec.get("profit", float("nan")))

    scenarios = [
        tuple(s) for s in p3.SCENARIOS
        if not args.only_scenario or s[0] in set(args.only_scenario)
    ]
    batteries = [
        dict(b) for b in p3.BATTERIES
        if not args.only_battery or b["name"] in set(args.only_battery)
    ]
    tasks = [(scenario, battery) for battery in batteries for scenario in scenarios]
    tasks = [t for i, t in enumerate(tasks) if i % args.num_shards == args.shard_index]
    print(f"shard {args.shard_index}/{args.num_shards}: {len(tasks)} cells", flush=True)

    for scenario, battery in tasks:
        label = scenario[0]
        bname = battery["name"]
        out_path = cells_dir / f"oracle_mi__{bname}__{label}.json"
        if out_path.is_file():
            print(f"skip existing {out_path.name}", flush=True)
            continue
        entry = scenario_data[label]
        processed = entry["processed"]
        curves = entry["curves"]
        depth = entry["depth"]
        solver = AEMOOracleSolver(
            battery_capacity=battery["capacity"],
            max_battery_flow=battery["max_flow"],
            step_duration=battery["step_h"],
            init_soc=battery["init_soc"],
            min_soc=0.0,
            max_soc=battery["capacity"],
        )
        t0 = time.perf_counter()
        pt = solver.solve(processed, verbose=False)
        pt_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        mi = solver.solve_mi(
            processed,
            curves,
            depth,
            impact_intensity=1.0,
            max_iter=args.max_iter,
            tol=args.tol,
            price_tol=args.price_tol,
            verbose=False,
        )
        mi_time = time.perf_counter() - t0
        legacy_label = f"piecewise_merit_order_oraclemi_{bname}_{label}"
        legacy_profit = legacy.get(legacy_label)
        record = {
            "cell": f"{bname}__{label}",
            "scenario": label,
            "battery": bname,
            "battery_capacity_mwh": float(battery["capacity"]),
            "battery_max_flow_mw": float(battery["max_flow"]),
            "n_intervals": int(processed.shape[0]),
            "action_dim": None,
            "surface": "piecewise_merit_order_impact_9cell",
            "max_iter": args.max_iter,
            "tol": args.tol,
            "price_tol": args.price_tol,
            "pt_profit": float(pt.total_profit),
            "pt_energy_revenue": float(pt.energy_revenue),
            "pt_fcas_revenue": float(pt.fcas_revenue),
            "pt_solver_status": int(pt.solver_status),
            "pt_time_s": pt_time,
            "legacy_mi_profit": legacy_profit,
            "legacy_mi_ratio_to_pt": (
                float(legacy_profit / pt.total_profit)
                if legacy_profit is not None and pt.total_profit != 0 else None
            ),
            "corrected_mi_profit": float(mi.total_profit),
            "corrected_mi_energy_revenue": float(mi.energy_revenue),
            "corrected_mi_fcas_revenue": float(mi.fcas_revenue),
            "corrected_mi_ratio_to_pt": (
                float(mi.total_profit / pt.total_profit) if pt.total_profit != 0 else None
            ),
            "corrected_mi_converged": mi.converged,
            "corrected_mi_iterations": mi.iterations,
            "corrected_mi_price_residual": mi.price_residual,
            "corrected_mi_price_residual_relative": mi.price_residual_relative,
            "corrected_mi_endpoint_clip_rate": mi.endpoint_clip_rate,
            "profit_history": mi.profit_history,
            "corrected_mi_tracks_pt": (
                bool(mi.total_profit <= pt.total_profit + 1e-6)
                if mi.converged else None
            ),
            "mi_time_s": mi_time,
            "supply_curve_diagnostics": supply_curve_diagnostics(curves, processed),
        }
        out_path.write_text(json.dumps(record, indent=2) + "\n")
        print(
            f"{bname}/{label}: PT=${pt.total_profit:,.0f} "
            f"legacy_MI=${legacy_profit if legacy_profit is None else round(legacy_profit):,} "
            f"corrected_MI=${mi.total_profit:,.0f} converged={mi.converged} "
            f"iters={mi.iterations} residual={mi.price_residual:.3f} ({mi_time:.1f}s)",
            flush=True,
        )

    print(f"shard {args.shard_index} complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
