"""
AEMO Oracle Solver — perfect-foresight LP co-optimizer for energy + 8 FCAS services.

Provides the theoretical maximum profit (upper bound) for a battery participating
in the NEM energy spot market and all 8 FCAS services, given perfect knowledge
of future prices.

Two variants (same LP, different price sources):
  - Oracle_PT (price-taking): uses historical RRP/FCAS prices as-is.
  - Oracle_MI (market-impact): uses realized prices from the impact model (Phase 2+).

Formulation:
  Maximise Σ_t [ energy_revenue_t + fcas_revenue_t ]
  subject to SOC dynamics, charge/discharge rate limits, and FCAS + energy
  competing for the same battery headroom (matching _compute_fcas_enablement constraints).
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime

import numpy as np
import polars as pl
from scipy.optimize import linprog
from scipy.sparse import bmat, csr_matrix, eye, vstack


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class OracleResult:
    """Output of the Oracle LP solver for a single episode."""
    total_profit: float          # $/episode
    energy_revenue: float        # $/ep
    fcas_revenue: float          # $/ep
    total_dispatch_mwh: float    # total MWh discharged over episode
    total_charge_mwh: float      # total MWh charged over episode
    n_intervals: int
    optimal_dispatch: np.ndarray       # (T,) net dispatch MW (+ discharge, - charge)
    optimal_raise_bids: np.ndarray     # (T, 8) FCAS raise bid MW
    optimal_lower_bids: np.ndarray     # (T, 8) FCAS lower bid MW
    optimal_soc: np.ndarray            # (T+1,) SOC at start of each interval
    per_step_fcas_revenue: np.ndarray  # (T,) FCAS revenue per step
    per_step_energy_revenue: np.ndarray  # (T,) energy revenue per step
    solver_status: int
    solver_message: str
    # Oracle_MI fixed-point diagnostics (None for the plain PT solve).
    converged: Optional[bool] = None
    iterations: Optional[int] = None
    price_residual: Optional[float] = None
    price_residual_relative: Optional[float] = None
    profit_history: list = field(default_factory=list)
    endpoint_clip_rate: Optional[float] = None


# ---------------------------------------------------------------------------
# FCAS service index constants.
#
# NOTE: this grouped raise/lower order is the Oracle's *internal* order and does
# NOT match the environment's interleaved full_fcas action order
# (AEMOBatteryTradingEnv._fcas_services:
#   RAISEREG, LOWERREG, RAISE6SEC, LOWER6SEC, RAISE60SEC, LOWER60SEC, RAISE5MIN, LOWER5MIN).
# Use ``oracle_fcas_bids_to_env_order`` to map bid arrays into the env layout.
# ---------------------------------------------------------------------------

FCAS_SERVICES_RAISE = ['RAISE6SEC', 'RAISE60SEC', 'RAISE5MIN', 'RAISEREG']
FCAS_SERVICES_LOWER = ['LOWER6SEC', 'LOWER60SEC', 'LOWER5MIN', 'LOWERREG']
FCAS_SERVICES = FCAS_SERVICES_RAISE + FCAS_SERVICES_LOWER
N_FCAS = len(FCAS_SERVICES)          # 8
N_FCAS_RAISE = len(FCAS_SERVICES_RAISE)  # 4
N_FCAS_LOWER = len(FCAS_SERVICES_LOWER)  # 4

_ORACLE_RAISE_INDEX = {svc: i for i, svc in enumerate(FCAS_SERVICES_RAISE)}
_ORACLE_LOWER_INDEX = {svc: i for i, svc in enumerate(FCAS_SERVICES_LOWER)}


def oracle_fcas_bids_to_env_order(
    optimal_raise_bids,
    optimal_lower_bids,
    env_fcas_order,
    max_flow: float,
) -> np.ndarray:
    """Map Oracle grouped raise/lower bids into the environment's full_fcas order.

    The Oracle solves raise and lower services as separate grouped vectors
    (``FCAS_SERVICES_RAISE`` / ``FCAS_SERVICES_LOWER``), while the env lays out
    all 8 services interleaved (``AEMOBatteryTradingEnv._fcas_services``).

    Args:
        optimal_raise_bids: array-like ``(T, 4)`` raise bids in MW.
        optimal_lower_bids: array-like ``(T, 4)`` lower bids in MW.
        env_fcas_order: iterable of the 8 service names in env action order.
        max_flow: battery MW rating used to normalise bids into [0, 1].

    Returns:
        ``np.ndarray`` of shape ``(T, 8)`` with bids in ``env_fcas_order``,
        clipped to [0, 1].
    """
    raise_bids = np.asarray(optimal_raise_bids, dtype=float)
    lower_bids = np.asarray(optimal_lower_bids, dtype=float)
    out = np.zeros((raise_bids.shape[0], N_FCAS), dtype=float)
    for i, svc in enumerate(env_fcas_order):
        if svc.startswith('RAISE'):
            src, idx = raise_bids, _ORACLE_RAISE_INDEX[svc]
        else:
            src, idx = lower_bids, _ORACLE_LOWER_INDEX[svc]
        out[:, i] = np.clip(src[:, idx] / max_flow, 0.0, 1.0)
    return out


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class AEMOOracleSolver:
    """
    Perfect-foresight LP co-optimizer for battery energy + 8 FCAS markets.

    Builds a time-coupled LP over T 5-min intervals (default 1728 = 144 h)
    and solves with scipy.optimize.linprog (HiGHS).
    """

    def __init__(self,
                 battery_capacity: float = 10.0,    # MWh
                 max_battery_flow: float = 5.0,     # MW
                 step_duration: float = 0.5,        # hours
                 init_soc: float = 5.0,             # MWh
                 min_soc: float = 0.0,
                 max_soc: float = 10.0):
        self.capacity = battery_capacity
        self.max_flow = max_battery_flow
        self.step_h = step_duration
        self.init_soc = init_soc
        self.min_soc = min_soc
        self.max_soc = max_soc

    def solve(self, prices: pl.DataFrame, region: str = "",
              verbose: bool = False,
              soc_waypoints: dict[int, float] | None = None,
              deg_cost_per_mwh: float = 0.0) -> OracleResult:
        """
        Solve the Oracle LP for a single episode.

        Args:
            prices: DataFrame with columns
                ['SETTLEMENTDATE', 'RRP', 'FCAS_RAISE6SEC', 'FCAS_RAISE60SEC',
                 'FCAS_RAISE5MIN', 'FCAS_RAISEREG',
                 'FCAS_LOWER6SEC', 'FCAS_LOWER60SEC', 'FCAS_LOWER5MIN', 'FCAS_LOWERREG']
            region: Optional region name for logging.
            verbose: Print solver progress.
            soc_waypoints: Optional mapping {interval_index: target_soc_mwh} pinning
                the SOC at the START of the given intervals. Used by the hierarchical
                executor: a learned DT predicts a coarse target-SOC trajectory and the
                LP co-optimizes energy + FCAS within each segment while tracking it.
            deg_cost_per_mwh: Optional linear throughput degradation surrogate
                ($/MWh charged or discharged, added to the objective). Makes the
                executor degradation-aware; the degradation-blind Oracle is
                deg_cost_per_mwh=0.0 (default).

        Returns:
            OracleResult with optimal trajectory and total profit.
        """
        T = prices.height
        if T == 0:
            raise ValueError("Empty prices DataFrame")

        # ---- extract price vectors ----
        rrp = prices['RRP'].to_numpy().astype(float)              # (T,)
        fcas_prices = np.zeros((T, N_FCAS), dtype=float)
        for i, svc in enumerate(FCAS_SERVICES):
            col = f'FCAS_{svc}'
            if col in prices.columns:
                fcas_prices[:, i] = prices[col].to_numpy().astype(float)

        # ---- variable indexing ----
        # Per interval t ∈ [0, T-1]:
        #   charge[t]        idx = t*VARS_PER_T + 0
        #   discharge[t]     idx = t*VARS_PER_T + 1
        #   soc[t]           idx = t*VARS_PER_T + 2
        #   raise_bid[t*4 + r]  for r=0..3  idx = t*VARS_PER_T + 3 + r
        #   lower_bid[t*4 + l]  for l=0..3  idx = t*VARS_PER_T + 7 + l
        #   raise_hdrm[t]    idx = t*VARS_PER_T + 11
        #   lower_hdrm[t]    idx = t*VARS_PER_T + 12
        # Total vars per interval:
        N = 2 + 1 + N_FCAS + 2  # = 13
        # Additional variable: soc[T] (terminal SOC after last interval)
        total_vars = T * N + 1  # +1 for terminal soc[T]
        soc_T_idx = T * N

        # Helper: extract slice for variable v at timestep t
        def idx(t, v): return t * N + v

        I_C = 0   # charge
        I_D = 1   # discharge
        I_S = 2   # soc (at START of interval)
        IR = 3    # raise bids  (offset, 4 vars)
        IL = 7    # lower bids  (offset, 4 vars)
        I_RH = 11 # raise headroom
        I_LH = 12 # lower headroom

        # ---- bounds ----
        ub = np.full(total_vars, np.inf)
        lb = np.zeros(total_vars)
        for t in range(T):
            ub[idx(t, I_C)] = self.max_flow
            ub[idx(t, I_D)] = self.max_flow
            ub[idx(t, I_S)] = self.max_soc
            lb[idx(t, I_S)] = self.min_soc
            for r in range(N_FCAS_RAISE):
                ub[idx(t, IR + r)] = self.max_flow
            for l in range(N_FCAS_LOWER):
                ub[idx(t, IL + l)] = self.max_flow
            ub[idx(t, I_RH)] = self.max_flow
            ub[idx(t, I_LH)] = self.max_flow
        ub[soc_T_idx] = self.max_soc
        lb[soc_T_idx] = self.min_soc

        # ---- objective (maximize profit → minimize -profit) ----
        # Optional linear throughput degradation surrogate: each MWh of charge
        # or discharge is charged degradation_cost_per_mwh. Cycle aging scales
        # roughly with throughput, so this linear penalty is a first-order
        # proxy for the env's rainflow/real-world degradation (which the LP
        # cannot model exactly). Pass 0.0 (default) to keep the degradation-
        # blind Oracle behaviour.
        deg_per_mwh = float(deg_cost_per_mwh or 0.0)
        c = np.zeros(total_vars)
        for t in range(T):
            step_mwh = self.step_h
            # Energy revenue: discharge * RRP * step_h - charge * RRP * step_h
            # (sell at RRP when discharging, pay RRP when charging)
            c[idx(t, I_D)] = -rrp[t] * step_mwh + deg_per_mwh * step_mwh
            c[idx(t, I_C)] = rrp[t] * step_mwh + deg_per_mwh * step_mwh

            # FCAS revenue
            for r in range(N_FCAS_RAISE):
                price = fcas_prices[t, r]
                c[idx(t, IR + r)] = -price * step_mwh
            for l in range(N_FCAS_LOWER):
                price = fcas_prices[t, N_FCAS_RAISE + l]
                c[idx(t, IL + l)] = -price * step_mwh
        # c is the gradient of -profit, so linprog minimizes c^T x = -profit

        # ---- equality constraints ----
        # SOC(t+1) = SOC(t) - (discharge - charge) * step_h
        # => SOC(t+1) - SOC(t) + discharge*step_h - charge*step_h = 0
        A_eq_rows = []
        b_eq = []
        row = 0
        init_soc = self.init_soc

        for t in range(T):
            # At t=0: soc[0] is fixed. But soc[0] is the START SOC of interval 0.
            # We add a constraint: soc[0] = init_soc (via equality constraint)
            if t == 0:
                r = np.zeros(total_vars)
                r[idx(0, I_S)] = 1.0
                A_eq_rows.append(csr_matrix(r))
                b_eq.append(init_soc)
                row += 1

            # SOC update: soc[t+1] = soc[t] - (discharge[t] - charge[t]) * step_h
            r = np.zeros(total_vars)
            next_soc_idx = idx(t+1, I_S) if t+1 < T else soc_T_idx
            r[next_soc_idx] = 1.0              # soc[t+1]
            r[idx(t, I_S)] = -1.0              # -soc[t]
            r[idx(t, I_D)] = self.step_h       # + discharge * step_h
            r[idx(t, I_C)] = -self.step_h      # - charge * step_h
            A_eq_rows.append(csr_matrix(r))
            b_eq.append(0.0)
            row += 1

        # SOC waypoints: pin soc[t] = target for the hierarchical executor.
        # Waypoint t is the SOC at the START of interval t. t == T pins the
        # terminal SOC (the soc_T_idx variable).
        if soc_waypoints:
            for wpt_t, wpt_soc in sorted(soc_waypoints.items()):
                wpt_t = int(wpt_t)
                if wpt_t < 0 or wpt_t > T:
                    raise ValueError(f"Invalid soc waypoint interval {wpt_t}; must be in [0, {T}]")
                wpt_soc = float(wpt_soc)
                if wpt_soc < self.min_soc - 1e-6 or wpt_soc > self.max_soc + 1e-6:
                    raise ValueError(
                        f"soc waypoint at t={wpt_t} is {wpt_soc} MWh, outside "
                        f"[{self.min_soc}, {self.max_soc}]"
                    )
                r = np.zeros(total_vars)
                r[soc_T_idx if wpt_t == T else idx(wpt_t, I_S)] = 1.0
                A_eq_rows.append(csr_matrix(r))
                b_eq.append(wpt_soc)
                row += 1

        A_eq = vstack(A_eq_rows) if A_eq_rows else csr_matrix((0, total_vars))
        b_eq = np.array(b_eq)

        # ---- inequality constraints (A_ub @ x <= b_ub) ----
        A_ub_rows = []
        b_ub = []

        for t in range(T):
            prev_soc_idx = idx(t, I_S)
            soc_val = None  # not directly used in LP (it's a variable)

            # 1) sum(raise_bid) + discharge_t <= raise_headroom_t
            #    (env: discharging consumes raise headroom; raise_used = max(0, -actual_power))
            r = np.zeros(total_vars)
            r[idx(t, I_RH)] = -1.0
            r[idx(t, I_D)] = 1.0
            for rv in range(N_FCAS_RAISE):
                r[idx(t, IR + rv)] = 1.0
            A_ub_rows.append(csr_matrix(r))
            b_ub.append(0.0)

            # 2) sum(lower_bid) + charge_t <= lower_headroom_t
            #    (env: charging consumes lower headroom; lower_used = max(0, actual_power))
            r = np.zeros(total_vars)
            r[idx(t, I_LH)] = -1.0
            r[idx(t, I_C)] = 1.0
            for lv in range(N_FCAS_LOWER):
                r[idx(t, IL + lv)] = 1.0
            A_ub_rows.append(csr_matrix(r))
            b_ub.append(0.0)

            # 3) raise_headroom <= soc[t] / step_duration
            #    => raise_headroom * step_h - soc[t] <= 0
            if self.step_h > 0:
                r = np.zeros(total_vars)
                r[idx(t, I_RH)] = self.step_h
                r[prev_soc_idx] = -1.0
                A_ub_rows.append(csr_matrix(r))
                b_ub.append(0.0)

            # 4) lower_headroom <= (capacity - soc[t]) / step_duration
            #    => lower_headroom * step_h + soc[t] <= capacity
            if self.step_h > 0:
                r = np.zeros(total_vars)
                r[idx(t, I_LH)] = self.step_h
                r[prev_soc_idx] = 1.0
                A_ub_rows.append(csr_matrix(r))
                b_ub.append(self.capacity)

        A_ub = vstack(A_ub_rows) if A_ub_rows else csr_matrix((0, total_vars))
        b_ub = np.array(b_ub)

        # ---- solve ----
        if verbose:
            print(f"[Oracle] Solving LP: {total_vars} vars, "
                  f"{len(b_eq)} eq + {len(b_ub)} ineq constraints "
                  f"({region}, {T} intervals)")

        res = linprog(
            c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
            bounds=list(zip(lb, ub)),
            method='highs',
            options={'disp': verbose, 'time_limit': 300}
        )

        if verbose:
            print(f"[Oracle] Status {res.status}: {res.message}")

        # ---- unpack solution ----
        if not (res.success or res.status == 4):
            print(f"[Oracle] Solver failed: {res.message}")
            return OracleResult(
                total_profit=-1e12, energy_revenue=0.0, fcas_revenue=0.0,
                total_dispatch_mwh=0.0, total_charge_mwh=0.0,
                n_intervals=T,
                optimal_dispatch=np.zeros(T),
                optimal_raise_bids=np.zeros((T, N_FCAS_RAISE)),
                optimal_lower_bids=np.zeros((T, N_FCAS_LOWER)),
                optimal_soc=np.full(T+1, self.init_soc),
                per_step_fcas_revenue=np.zeros(T),
                per_step_energy_revenue=np.zeros(T),
                solver_status=res.status, solver_message=res.message,
            )

        x = res.x
        profit = -res.fun  # negate because we minimized -profit

        dispatch = np.array([x[idx(t, I_D)] - x[idx(t, I_C)] for t in range(T)])
        raise_bid = np.array([[x[idx(t, IR + r)] for r in range(N_FCAS_RAISE)]
                               for t in range(T)])
        lower_bid = np.array([[x[idx(t, IL + l)] for l in range(N_FCAS_LOWER)]
                               for t in range(T)])

        # Recompute SOC from variables
        soc = np.zeros(T + 1)
        soc[0] = x[idx(0, I_S)]
        for t in range(1, T + 1):
            soc[t] = (x[idx(t-1, I_S)]
                      - (x[idx(t-1, I_D)] - x[idx(t-1, I_C)]) * self.step_h)

        # Per-step revenues
        energy_rev = np.array([
            (x[idx(t, I_D)] - x[idx(t, I_C)]) * rrp[t] * self.step_h
            for t in range(T)
        ])
        fcas_rev = np.array([
            sum(x[idx(t, IR + r)] * fcas_prices[t, r]
                for r in range(N_FCAS_RAISE)) * self.step_h
            + sum(x[idx(t, IL + l)] * fcas_prices[t, N_FCAS_RAISE + l]
                  for l in range(N_FCAS_LOWER)) * self.step_h
            for t in range(T)
        ])

        # Sanity: check SOC bounds
        if np.any(soc < -0.01) or np.any(soc > self.max_soc + 0.01):
            print(f"  [Oracle] WARNING: SOC out of bounds [{soc.min():.2f}, {soc.max():.2f}]")

        total_dispatch_mwh = float(dispatch[dispatch > 0].sum() * self.step_h)
        total_charge_mwh = float((-dispatch[dispatch < 0]).sum() * self.step_h)

        result = OracleResult(
            total_profit=float(profit),
            energy_revenue=float(energy_rev.sum()),
            fcas_revenue=float(fcas_rev.sum()),
            total_dispatch_mwh=total_dispatch_mwh,
            total_charge_mwh=total_charge_mwh,
            n_intervals=T,
            optimal_dispatch=dispatch,
            optimal_raise_bids=raise_bid,
            optimal_lower_bids=lower_bid,
            optimal_soc=soc,
            per_step_fcas_revenue=fcas_rev,
            per_step_energy_revenue=energy_rev,
            solver_status=res.status,
            solver_message=res.message,
        )

        if verbose:
            print(f"  Profit: ${result.total_profit:,.0f}/ep (energy ${result.energy_revenue:,.0f} + FCAS ${result.fcas_revenue:,.0f})")
            print(f"  Dispatch: {total_dispatch_mwh:.0f} MWh, charge: {total_charge_mwh:.0f} MWh")

        return result

    def solve_mi(
        self,
        prices: pl.DataFrame,
        supply_curves: pl.DataFrame,
        fcas_depth: pl.DataFrame,
        impact_intensity: float = 1.0,
        max_iter: int = 25,
        tol: float = 1e-3,
        verbose: bool = False,
        soc_waypoints: dict[int, float] | None = None,
        deg_cost_per_mwh: float = 0.0,
        price_tol: float = 1e-3,
    ) -> OracleResult:
        """
        Oracle_MI: impact-aware LP via iterative price convergence.

        Repeatedly solves the Oracle LP, updating prices at each iteration
        using the piecewise-linear merit-order impact model so that the
        LP sees the realized (impacted) prices its own actions would create.
        Converges to a fixed point where the solution is consistent with the
        impacted prices it generates.

        Args:
            prices: DataFrame with RRP, FCAS_* columns.
            supply_curves: from build_supply_curve(); indexed by SETTLEMENTDATE.
            fcas_depth: from aggregate_fcas_market_depth().
            impact_intensity: scaling factor for impact effect.
            max_iter: maximum fixed-point iterations.
            tol: convergence tolerance on profit change.
            verbose: print iteration progress.
            soc_waypoints: optional SOC waypoint pins (hierarchical executor).
            deg_cost_per_mwh: optional linear throughput degradation surrogate.
        """
        # Pre-index supply curves for O(1) lookup
        supply_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if supply_curves is not None and supply_curves.height > 0:
            for row in supply_curves.group_by('SETTLEMENTDATE', maintain_order=True).agg([
                pl.col('MARGINAL_COST'), pl.col('CUMULATIVE_MW'),
            ]).iter_rows(named=True):
                dt = row['SETTLEMENTDATE']
                ts = int(dt.timestamp()) if hasattr(dt, 'timestamp') else int(dt)
                supply_map[ts] = (
                    np.asarray(row['MARGINAL_COST'], dtype=float),
                    np.asarray(row['CUMULATIVE_MW'], dtype=float),
                )

        # Pre-index FCAS depth
        fcas_depth_map: dict[int, dict[str, float]] = {}
        if fcas_depth is not None and fcas_depth.height > 0:
            depth_cols = [c for c in fcas_depth.columns if c.startswith('FCAS_DEPTH_')]
            if depth_cols:
                for row in fcas_depth.select(['SETTLEMENTDATE'] + depth_cols).iter_rows(named=True):
                    dt = row['SETTLEMENTDATE']
                    ts = int(dt.timestamp()) if hasattr(dt, 'timestamp') else int(dt)
                    svc_map = {}
                    for c in depth_cols:
                        svc_name = c.replace('FCAS_DEPTH_', '').replace('_MW', '')
                        svc_map[svc_name] = float(row[c] or 0)
                fcas_depth_map[ts] = svc_map

        # --- Iterative fixed-point loop -------------------------------------
        # Anchor every price update to the *base* (input) prices.  The old loop
        # updated from current_prices, which accumulated the impact delta on
        # already-impacted prices at every iteration (and multiplied the FCAS
        # attenuation repeatedly), so it was not a fixed-point map at all.
        base_prices = prices
        current_prices = prices.clone()
        prev_profit: float | None = None
        profit_history: list[dict] = []
        converged = False
        iterations = 0
        price_residual = float("nan")
        price_residual_relative = float("nan")
        endpoint_clip_rate = float("nan")
        result = None

        for iteration in range(max_iter):
            result = self.solve(current_prices, verbose=False,
                                soc_waypoints=soc_waypoints,
                                deg_cost_per_mwh=deg_cost_per_mwh)
            iterations = iteration + 1

            # Apply the impact map to the *base* prices using this iteration's
            # trajectory.  This is the direct fixed-point residual T(P) - P.
            new_rrp, new_fcas, map_diag = compute_impacted_prices(
                base_prices=base_prices,
                supply_map=supply_map,
                fcas_depth_map=fcas_depth_map,
                optimal_dispatch=result.optimal_dispatch,
                optimal_raise_bids=result.optimal_raise_bids,
                optimal_lower_bids=result.optimal_lower_bids,
                impact_intensity=impact_intensity,
            )
            endpoint_clip_rate = float(map_diag["endpoint_clip_rate"])
            cur_rrp = current_prices['RRP'].to_numpy().astype(float)
            rrp_residual = float(np.max(np.abs(new_rrp - cur_rrp))) if cur_rrp.size else 0.0
            fcas_residual = 0.0
            for i, svc in enumerate(FCAS_SERVICES):
                col = f'FCAS_{svc}'
                if col in current_prices.columns:
                    cur_col = current_prices[col].to_numpy().astype(float)
                    if cur_col.size:
                        fcas_residual = max(fcas_residual, float(np.max(np.abs(new_fcas[:, i] - cur_col))))
            price_residual = max(rrp_residual, fcas_residual)
            price_scale = max(
                1.0,
                float(np.max(np.abs(cur_rrp))) if cur_rrp.size else 1.0,
                float(np.max(np.abs(new_rrp))) if new_rrp.size else 1.0,
            )
            price_residual_relative = price_residual / price_scale
            profit_change = (
                abs(result.total_profit - prev_profit)
                if prev_profit is not None else float("inf")
            )
            profit_rel = (
                profit_change / max(1.0, abs(prev_profit))
                if prev_profit is not None else float("inf")
            )
            profit_history.append({
                "iteration": iteration,
                "profit": float(result.total_profit),
                "energy_revenue": float(result.energy_revenue),
                "fcas_revenue": float(result.fcas_revenue),
                "profit_change": float(profit_change) if np.isfinite(profit_change) else None,
                "profit_change_relative": float(profit_rel) if np.isfinite(profit_rel) else None,
                "price_residual_max_abs": float(price_residual),
                "price_residual_relative": float(price_residual_relative),
                "endpoint_clip_rate": float(endpoint_clip_rate),
            })

            if verbose:
                tag = "identity" if iteration == 0 else f"iter {iteration}"
                print(f"  [Oracle_MI] {tag}: profit=${result.total_profit:,.0f} "
                      f"(energy ${result.energy_revenue:,.0f} + FCAS ${result.fcas_revenue:,.0f}) "
                      f"residual=${price_residual:,.4f} rel={price_residual_relative:.3e} "
                      f"clip={endpoint_clip_rate:.3f}")

            # Converged only when both the fixed-point price residual and the
            # profit change are small.  At iteration 0 prev_profit is None, so
            # residual alone decides whether the base prices are already a fixed
            # point (e.g. a zero-dispatch / no-impact case).
            if (
                price_residual_relative <= price_tol
                and (prev_profit is None or profit_rel <= tol)
            ):
                converged = True
                if verbose:
                    print(f"  [Oracle_MI] Converged at iter {iteration} "
                          f"(max price residual ${price_residual:,.4f})")
                break

            prev_profit = result.total_profit
            # Update from base prices, not from the already-impacted prices.
            new_price_df = base_prices.clone()
            new_price_df = new_price_df.with_columns(pl.Series('RRP', new_rrp))
            for i, svc in enumerate(FCAS_SERVICES):
                col = f'FCAS_{svc}'
                if col in new_price_df.columns:
                    new_price_df = new_price_df.with_columns(pl.Series(col, new_fcas[:, i]))
            current_prices = new_price_df

        assert result is not None
        result.converged = bool(converged)
        result.iterations = int(iterations)
        result.price_residual = None if not np.isfinite(price_residual) else float(price_residual)
        result.price_residual_relative = (
            None if not np.isfinite(price_residual_relative) else float(price_residual_relative)
        )
        result.profit_history = profit_history
        result.endpoint_clip_rate = (
            None if not np.isfinite(endpoint_clip_rate) else float(endpoint_clip_rate)
        )
        if not converged and verbose:
            print(f"  [Oracle_MI] NOT CONVERGED after {iterations} iterations "
                  f"(max price residual ${price_residual:,.4f})")
        if verbose:
            print(f"  [Oracle_MI] Final: ${result.total_profit:,.0f}/ep "
                  f"(energy ${result.energy_revenue:,.0f} + FCAS ${result.fcas_revenue:,.0f}); "
                  f"converged={converged}")

        return result


def compute_impacted_prices(
    *,
    base_prices: pl.DataFrame,
    supply_map: dict[int, tuple[np.ndarray, np.ndarray]],
    fcas_depth_map: dict[int, dict[str, float]],
    optimal_dispatch: np.ndarray,
    optimal_raise_bids: np.ndarray,
    optimal_lower_bids: np.ndarray,
    impact_intensity: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Direct market-impact price map anchored to base prices.

    ``optimal_dispatch`` follows the LP convention: positive = discharge
    (reduces effective demand / price), negative = charge (raises demand /
    price).  Output prices are a pure function of the base frame and the
    supplied trajectory, so iterating ``solve_mi`` never accumulates prior
    iterations' impact deltas.
    """
    T = int(len(optimal_dispatch))
    if 'RRP' in base_prices.columns:
        base_rrp = base_prices['RRP'].to_numpy().astype(float)
    else:
        base_rrp = np.zeros(T, dtype=float)
    base_demand = (
        base_prices['TOTALDEMAND'].to_numpy().astype(float)
        if 'TOTALDEMAND' in base_prices.columns
        else np.full(T, 1000.0, dtype=float)
    )
    ts_list = []
    if 'SETTLEMENTDATE' in base_prices.columns:
        ts_list = [
            int(dt.timestamp()) if hasattr(dt, 'timestamp') else int(dt)
            for dt in base_prices['SETTLEMENTDATE']
        ]
    base_fcas = np.zeros((T, N_FCAS), dtype=float)
    for i, svc in enumerate(FCAS_SERVICES):
        col = f'FCAS_{svc}'
        if col in base_prices.columns:
            base_fcas[:, i] = base_prices[col].to_numpy().astype(float)

    new_rrp = np.zeros(T, dtype=float)
    new_fcas = np.zeros((T, N_FCAS), dtype=float)
    n_curve_intervals = 0
    n_endpoint_clipped = 0
    n_missing_curve = 0
    n_nonpositive_demand = 0

    for t in range(T):
        net_disp = float(optimal_dispatch[t])
        demand = float(base_demand[t]) if t < len(base_demand) else 1000.0
        ts = ts_list[t] if t < len(ts_list) else t
        base_price_t = float(base_rrp[t]) if t < len(base_rrp) else 0.0

        sup = supply_map.get(ts)
        if sup is None:
            new_rrp[t] = base_price_t
            n_missing_curve += 1
        elif demand <= 0:
            new_rrp[t] = base_price_t
            n_nonpositive_demand += 1
        else:
            costs, cum_mw = sup
            # Recalibrate the raw fuel-tier curve once to the base interval RRP
            # (shift is constant in demand, so interp(demand, adj) == base_rrp).
            baseline = float(np.interp(demand, cum_mw, costs))
            shift = base_price_t - baseline
            costs_adj = costs + shift
            eff = demand - net_disp  # discharge reduces effective demand
            n_curve_intervals += 1
            if eff <= cum_mw[0]:
                sup_price = float(costs_adj[0])
                n_endpoint_clipped += 1
            elif eff >= cum_mw[-1]:
                sup_price = float(costs_adj[-1])
                n_endpoint_clipped += 1
            else:
                sup_price = float(np.interp(eff, cum_mw, costs_adj))
            new_rrp[t] = base_price_t + impact_intensity * (sup_price - base_price_t)

        # FCAS impact is also anchored to the base FCAS price (no repeated
        # multiplicative attenuation across iterations).
        for i, svc in enumerate(FCAS_SERVICES):
            bp_base = float(base_fcas[t, i])
            bp = bp_base
            if svc in FCAS_SERVICES_RAISE:
                bmw = float(optimal_raise_bids[t, FCAS_SERVICES_RAISE.index(svc)])
            else:
                bmw = float(optimal_lower_bids[t, FCAS_SERVICES_LOWER.index(svc)])
            if bmw > 0 and bp_base > 0:
                svc_map = fcas_depth_map.get(ts, {})
                dp = svc_map.get(svc.upper(), 0.0)
                if dp > 0:
                    bp = max(bp_base * (1.0 - impact_intensity * bmw / (dp + bmw)), 0.0)
            new_fcas[t, i] = bp

    denom = max(1, n_curve_intervals)
    diagnostics = {
        "n_curve_intervals": n_curve_intervals,
        "n_endpoint_clipped": n_endpoint_clipped,
        "endpoint_clip_rate": n_endpoint_clipped / denom,
        "n_missing_curve": n_missing_curve,
        "n_nonpositive_demand": n_nonpositive_demand,
    }
    return new_rrp, new_fcas, diagnostics
