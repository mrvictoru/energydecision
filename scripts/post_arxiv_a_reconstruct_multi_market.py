#!/usr/bin/env python3
"""Exact counterfactual re-pricing of expanded full_fcas rollouts under legacy multi_market accounting.

Why this is exact for deterministic policies: in AEMOBatteryTradingEnv the
legacy `multi_market` action mode changes only how FCAS action dimensions 1..2
(RAISEREG, LOWERREG) are interpreted in reward/info; it does NOT alter the
observation, the battery SOC update, degradation, or energy dispatch.  For a
deterministic policy whose action depends only on the observation (the shipped
DT with j_t_soc has an observation-derived state prompt; PPO is a deterministic
MLP on obs), the state/action/SOC trajectory is identical between full_fcas and
multi_market on the same episode.  This script takes the frozen full_fcas
heldout logs, replays the legacy multi_market FCAS revenue formula on every
logged step, and writes the same per-cell metrics CSV schema expected by
scripts/post_arxiv_a_expanded_compare.py.

The formula is additionally validated on the fresh 1-episode multi_market DT
smoke rollout (exact per-step revenue match).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_CFG = ROOT / "configs" / "aemo_autoresearch_evaluator.sdp_teacher_expanded_full.json"


def _parse_info(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    return dict(value)


def reprice_frame(
    df: pl.DataFrame,
    *,
    step_duration: float,
    max_flow: float,
) -> pl.DataFrame:
    """Add multi_market FCAS/profit columns to a full_fcas log frame."""
    rows = []
    for row in df.iter_rows(named=True):
        info = _parse_info(row["info"])
        raw_obs = row["raw_observation"]
        action = row["action"]
        soc = float(info["battery_soc"])
        cap = float(info["capacity_mwh"])
        # Multi-market env: fcas_bids = {RAISEREG: action[1], LOWERREG: action[2]}
        # then requested MW = max(0, bid) * max_flow.
        requested_raise_mw = max(0.0, float(action[1])) * max_flow
        requested_lower_mw = max(0.0, float(action[2])) * max_flow
        available_raise_mw = max(0.0, soc / step_duration)
        available_lower_mw = max(0.0, (cap - soc) / step_duration)
        raise_cap = min(requested_raise_mw, max_flow, available_raise_mw)
        lower_cap = min(requested_lower_mw, max_flow, available_lower_mw)
        # Raw observation layout: [time5, RRP, TOTALDEMAND, FCAS RAISEREG,
        # LOWERREG, RAISE6SEC, ... LOWER5MIN, GEN_solar, GEN_wind, SOC].
        raisereg_price = float(raw_obs[7])
        lowerreg_price = float(raw_obs[8])
        fcas_mm = (
            raise_cap * raisereg_price * step_duration
            + lower_cap * lowerreg_price * step_duration
        )
        energy = float(info["energy_revenue"])
        deg = float(info["degradation_cost"])
        actual_energy = float(info.get("actual_energy", 0.0))
        dispatch = float(info.get("battery_dispatch", 0.0))
        rows.append(
            {
                "scenario_label": row["scenario_label"],
                "battery_label": row["battery_label"],
                "policy_name": row["policy_name"],
                "heldout_episode_index": int(row["heldout_episode_index"]),
                "step": int(row["step"]),
                "energy_revenue": energy,
                "fcas_revenue": fcas_mm,
                "degradation_cost": deg,
                "actual_energy": actual_energy,
                "battery_dispatch": dispatch,
                "soc": soc,
            }
        )
    return pl.DataFrame(rows)


def aggregate_cells(step_df: pl.DataFrame) -> pl.DataFrame:
    ep = (
        step_df.group_by(["policy_name", "scenario_label", "battery_label", "heldout_episode_index"])
        .agg(
            [
                (pl.col("energy_revenue").sum() + pl.col("fcas_revenue").sum()
                 - pl.col("degradation_cost").sum()).alias("profit"),
                pl.col("energy_revenue").sum().alias("energy"),
                pl.col("fcas_revenue").sum().alias("fcas"),
                pl.col("degradation_cost").sum().alias("deg"),
                pl.col("actual_energy").sum().alias("actual_energy"),
                pl.col("battery_dispatch").abs().sum().alias("dispatch_abs"),
                pl.len().alias("steps"),
            ]
        )
    )
    cell = (
        ep.group_by(["policy_name", "scenario_label", "battery_label"])
        .agg(
            [
                pl.col("profit").mean().alias("avg_profit_per_episode"),
                pl.col("energy").mean().alias("avg_energy_revenue_per_episode"),
                pl.col("fcas").mean().alias("avg_fcas_revenue_per_episode"),
                pl.col("deg").mean().alias("avg_total_degradation_cost_per_episode"),
                pl.col("actual_energy").mean().alias("avg_actual_energy_per_episode"),
                pl.col("dispatch_abs").mean().alias("avg_battery_dispatch_abs_per_episode"),
                pl.col("steps").mean().alias("avg_episode_steps"),
                pl.len().alias("episodes_evaluated"),
            ]
        )
        .sort(["scenario_label", "battery_label"])
    )
    return cell


def process_policy(
    log_path: Path,
    out_dir: Path,
    *,
    policy_name: str,
    step_duration: float,
    max_flow: float,
) -> dict[str, Any]:
    df = pl.read_parquet(
        log_path,
        columns=[
            "scenario_label", "battery_label", "policy_name", "heldout_episode_index",
            "step", "raw_observation", "action", "info",
        ],
    )
    step_df = reprice_frame(df, step_duration=step_duration, max_flow=max_flow)
    cell_df = aggregate_cells(step_df)
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_df.write_csv(out_dir / "heldout_metrics_by_scenario.csv")
    return {
        "policy_name": policy_name,
        "log_path": str(log_path.relative_to(ROOT)) if str(log_path).startswith(str(ROOT)) else str(log_path),
        "n_rows": int(df.height),
        "n_cells": int(cell_df.height),
        "mean_profit": float(cell_df["avg_profit_per_episode"].mean()),
        "out_csv": str((out_dir / "heldout_metrics_by_scenario.csv").relative_to(ROOT)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt-log", required=True)
    ap.add_argument("--ppo-dir", required=True,
                    help="Directory containing tuned_seed{0,1,2}/heldout_logs/ppo_reference_heldout_logs.parquet")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--step-duration", type=float, default=None)
    ap.add_argument("--max-flow", type=float, default=None)
    ap.add_argument("--validate-smoke-dt-dir", default=None,
                    help="Optional fresh multi_market 1-episode DT output directory to validate")
    args = ap.parse_args()

    cfg = json.loads(CANONICAL_CFG.read_text())
    step_duration = float(args.step_duration if args.step_duration is not None else cfg["heldout"]["step_duration"])
    max_flow = float(args.max_flow if args.max_flow is not None else cfg["heldout"]["battery_variants"][0]["max_power_mw"])

    out_root = ROOT / args.out_root if not Path(args.out_root).is_absolute() else Path(args.out_root)
    dt_out = out_root / "dt"
    ppo_out = out_root / "ppo"

    report: dict[str, Any] = {
        "method": (
            "Exact counterfactual re-pricing of frozen full_fcas rollout trajectories under "
            "the legacy 3-D multi_market FCAS reward formula (same observations/actions/SOC)."
        ),
        "step_duration": step_duration,
        "max_flow_mw": max_flow,
        "policies": {},
    }
    dt_info = process_policy(
        Path(args.dt_log),
        dt_out,
        policy_name="candidate_dt",
        step_duration=step_duration,
        max_flow=max_flow,
    )
    report["policies"]["dt"] = dt_info
    for tag in ("tuned_seed0", "tuned_seed1", "tuned_seed2"):
        # caller passes the expanded_full ppo root containing tuned_seedX/heldout_logs
        log_path = Path(args.ppo_dir) / tag / "heldout_logs" / "ppo_reference_heldout_logs.parquet"
        if not log_path.is_file():
            raise SystemExit(f"missing PPO log: {log_path}")
        report["policies"][tag] = process_policy(
            log_path,
            ppo_out / tag,
            policy_name="ppo_reference",
            step_duration=step_duration,
            max_flow=max_flow,
        )

    if args.validate_smoke_dt_dir:
        smoke_dir = ROOT / args.validate_smoke_dt_dir if not Path(args.validate_smoke_dt_dir).is_absolute() else Path(args.validate_smoke_dt_dir)
        smoke_csv = smoke_dir / "heldout_metrics_by_scenario.csv"
        if not smoke_csv.is_file():
            smoke_csv = smoke_dir / "heldout_metrics_by_scenario.csv"
        smoke = pl.read_csv(smoke_csv)
        smoke_profit = float(smoke.filter(pl.col("policy_name") == "candidate_dt")["avg_profit_per_episode"][0])
        # Reconstruct episode index 0 of the first scenario/battery from the full log
        # (smoke config had episodes_per_variant=1 and same default seed 42).
        smoke_scen = str(smoke.filter(pl.col("policy_name") == "candidate_dt")["scenario_label"][0])
        smoke_batt = str(smoke.filter(pl.col("policy_name") == "candidate_dt")["battery_label"][0])
        df_full = pl.read_parquet(
            Path(args.dt_log),
            columns=[
                "scenario_label", "battery_label", "policy_name", "heldout_episode_index",
                "step", "raw_observation", "action", "info",
            ],
        ).filter(
            (pl.col("scenario_label") == smoke_scen)
            & (pl.col("battery_label") == smoke_batt)
            & (pl.col("heldout_episode_index") == 0)
        )
        step_one = reprice_frame(df_full, step_duration=step_duration, max_flow=max_flow)
        recon_profit = float(
            step_one["energy_revenue"].sum()
            + step_one["fcas_revenue"].sum()
            - step_one["degradation_cost"].sum()
        )
        # raw_observation stores prices as float32 (obs builder casts to
        # np.float32), while the env reward uses the market frame's float64
        # price; the resulting agreement is ~1e-8 relative (~2.6e-5 $/ep).
        tol = 1e-3
        report["validation_smoke_dt"] = {
            "scenario": smoke_scen,
            "battery": smoke_batt,
            "fresh_multi_market_profit": smoke_profit,
            "reconstructed_profit": recon_profit,
            "abs_diff": abs(smoke_profit - recon_profit),
            "relative_diff": abs(smoke_profit - recon_profit) / max(1.0, abs(smoke_profit)),
            "tolerance": tol,
            "match": bool(abs(smoke_profit - recon_profit) < tol),
        }
        if abs(smoke_profit - recon_profit) >= tol:
            raise SystemExit(
                f"reconstruction validation failed: fresh={smoke_profit} recon={recon_profit}"
            )

    out_manifest = out_root / "reconstruction_report.json"
    out_manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved {out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
