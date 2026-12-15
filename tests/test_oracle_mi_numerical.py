"""Regression tests for the Oracle_MI fixed-point diagnostics/fix."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from aemo_oracle_algo import (
    AEMOOracleSolver,
    FCAS_SERVICES,
    OracleResult,
    compute_impacted_prices,
)


_TS = datetime(2024, 1, 1, 0, 0, 0)


def _base_prices(rrp=(500.0, 500.0), demand=(200.0, 200.0)) -> pl.DataFrame:
    n = len(rrp)
    return pl.DataFrame(
        {
            "SETTLEMENTDATE": [_TS + timedelta(minutes=5 * i) for i in range(n)],
            "RRP": list(rrp),
            "TOTALDEMAND": list(demand),
            **{f"FCAS_{svc}": [0.0] * n for svc in FCAS_SERVICES},
        }
    )


def _supply_curve(timestamps: list[datetime]) -> pl.DataFrame:
    rows = []
    for ts in timestamps:
        rows.extend(
            [
                {"SETTLEMENTDATE": ts, "MARGINAL_COST": 20.0, "CUMULATIVE_MW": 100.0},
                {"SETTLEMENTDATE": ts, "MARGINAL_COST": 50.0, "CUMULATIVE_MW": 200.0},
                {"SETTLEMENTDATE": ts, "MARGINAL_COST": 100.0, "CUMULATIVE_MW": 300.0},
            ]
        )
    return pl.DataFrame(rows)


def _maps(prices: pl.DataFrame):
    ts = [int(dt.timestamp()) for dt in prices["SETTLEMENTDATE"]]
    supply_map = {
        t: (
            np.array([20.0, 50.0, 100.0]),
            np.array([100.0, 200.0, 300.0]),
        )
        for t in ts
    }
    return ts, supply_map


def test_compute_impacted_prices_sign_monotonic_and_intensity():
    prices = _base_prices(rrp=(500.0, 500.0), demand=(200.0, 200.0))
    ts, supply_map = _maps(prices)
    dispatch = np.array([50.0, -50.0])  # LP convention: + = discharge, - = charge
    raise_bids = np.zeros((2, 4))
    lower_bids = np.zeros((2, 4))
    new_rrp, _new_fcas, diag = compute_impacted_prices(
        base_prices=prices,
        supply_map=supply_map,
        fcas_depth_map={t: {} for t in ts},
        optimal_dispatch=dispatch,
        optimal_raise_bids=raise_bids,
        optimal_lower_bids=lower_bids,
        impact_intensity=1.0,
    )
    # Discharging lowers the realized price; charging raises it.
    assert new_rrp[0] < 500.0 < new_rrp[1]
    assert np.isclose(new_rrp[0], 485.0)
    assert np.isclose(new_rrp[1], 525.0)
    assert diag["endpoint_clip_rate"] == 0.0

    half_rrp, _, _ = compute_impacted_prices(
        base_prices=prices,
        supply_map=supply_map,
        fcas_depth_map={t: {} for t in ts},
        optimal_dispatch=dispatch,
        optimal_raise_bids=raise_bids,
        optimal_lower_bids=lower_bids,
        impact_intensity=0.5,
    )
    assert np.isclose(half_rrp[0], 492.5)
    assert np.isclose(half_rrp[1], 512.5)


def test_compute_impacted_prices_reports_endpoint_clipping():
    prices = _base_prices(rrp=(100.0,), demand=(150.0,))
    ts, supply_map = _maps(prices)
    # Large charge pushes effective demand (150 - (-250) = 400) past 300 MW.
    new_rrp, _, diag = compute_impacted_prices(
        base_prices=prices,
        supply_map=supply_map,
        fcas_depth_map={t: {} for t in ts},
        optimal_dispatch=np.array([-250.0]),
        optimal_raise_bids=np.zeros((1, 4)),
        optimal_lower_bids=np.zeros((1, 4)),
    )
    assert diag["n_endpoint_clipped"] == 1
    assert diag["endpoint_clip_rate"] == 1.0
    assert np.isfinite(new_rrp[0])


class _ScriptedOracleSolver(AEMOOracleSolver):
    """Fake LP solve returning a scripted dispatch sequence (no LP calls)."""

    def __init__(self, dispatches: list[np.ndarray], profits: list[float]):
        super().__init__(
            battery_capacity=10.0,
            max_battery_flow=5.0,
            step_duration=1 / 12,
            init_soc=5.0,
            min_soc=0.0,
            max_soc=10.0,
        )
        self._dispatches = dispatches
        self._profits = profits
        self.seen_rrp: list[np.ndarray] = []

    def solve(self, prices, **kwargs):  # type: ignore[override]
        idx = min(len(self.seen_rrp), len(self._dispatches) - 1)
        self.seen_rrp.append(prices["RRP"].to_numpy().astype(float).copy())
        T = prices.height
        dispatch = self._dispatches[idx]
        profit = self._profits[idx]
        return OracleResult(
            total_profit=float(profit),
            energy_revenue=float(profit),
            fcas_revenue=0.0,
            total_dispatch_mwh=0.0,
            total_charge_mwh=0.0,
            n_intervals=T,
            optimal_dispatch=dispatch,
            optimal_raise_bids=np.zeros((T, 4)),
            optimal_lower_bids=np.zeros((T, 4)),
            optimal_soc=np.full(T + 1, 5.0),
            per_step_fcas_revenue=np.zeros(T),
            per_step_energy_revenue=np.zeros(T),
            solver_status=0,
            solver_message="scripted",
        )


def test_solve_mi_anchors_updates_and_reports_convergence():
    prices = _base_prices(rrp=(50.0, 50.0), demand=(200.0, 200.0))
    curves = _supply_curve(list(prices["SETTLEMENTDATE"]))
    dispatch = np.array([50.0, -50.0])
    solver = _ScriptedOracleSolver([dispatch, dispatch, dispatch], [100.0, 100.0, 100.0])

    result = solver.solve_mi(
        prices,
        curves,
        fcas_depth=pl.DataFrame({"SETTLEMENTDATE": prices["SETTLEMENTDATE"]}),
        max_iter=5,
    )
    assert result.converged is True
    assert result.iterations == 2
    assert result.price_residual is not None and result.price_residual < 1e-9
    assert len(result.profit_history) == 2
    assert len(solver.seen_rrp) == 2
    # Iteration 1 must solve with the direct map prices (35, 65), not the
    # accumulated old-loop prices and not base prices again.
    assert np.isclose(solver.seen_rrp[0][0], 50.0)
    assert np.isclose(solver.seen_rrp[1][0], 35.0)
    assert np.isclose(solver.seen_rrp[1][1], 75.0)


def test_solve_mi_marks_oscillation_nonconverged():
    prices = _base_prices(rrp=(50.0, 50.0), demand=(200.0, 200.0))
    curves = _supply_curve(list(prices["SETTLEMENTDATE"]))
    d1 = np.array([50.0, -50.0])
    d2 = -d1
    solver = _ScriptedOracleSolver([d1, d2, d1, d2], [100.0, 90.0, 100.0, 90.0])
    result = solver.solve_mi(
        prices,
        curves,
        fcas_depth=pl.DataFrame({"SETTLEMENTDATE": prices["SETTLEMENTDATE"]}),
        max_iter=3,
    )
    assert result.converged is False
    assert result.iterations == 3
    assert result.price_residual is not None and result.price_residual > 1.0
    assert len(result.profit_history) == 3
