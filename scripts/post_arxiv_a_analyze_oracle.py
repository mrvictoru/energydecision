#!/usr/bin/env python3
"""Aggregate post-submission Oracle_MI diagnostic cell JSON files."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cells = []
    for path in sorted(Path(args.cells_dir).glob("oracle_mi__*.json")):
        cells.append(json.loads(path.read_text()))
    if not cells:
        raise SystemExit("no oracle_mi cell JSON files")

    legacy_ratios = [
        c["legacy_mi_ratio_to_pt"] for c in cells if c.get("legacy_mi_ratio_to_pt") is not None
    ]
    corrected_ratios = [
        c["corrected_mi_ratio_to_pt"] for c in cells if c.get("corrected_mi_ratio_to_pt") is not None
    ]
    converged = [c for c in cells if c.get("corrected_mi_converged") is True]
    nonconverged = [c for c in cells if c.get("corrected_mi_converged") is False]
    points_per_interval = [
        c["supply_curve_diagnostics"]["points_per_interval_mean"]
        for c in cells
        if c.get("supply_curve_diagnostics", {}).get("points_per_interval_mean") is not None
    ]
    max_gaps = [
        c["supply_curve_diagnostics"]["max_adjacent_cost_gap"]
        for c in cells
    ]
    max_cum_steps = [
        c["supply_curve_diagnostics"]["max_cumulative_mw_step"]
        for c in cells
    ]
    unique_tiers_sets = [
        tuple(c["supply_curve_diagnostics"].get("unique_cost_tiers", [])) for c in cells
    ]
    multi_tier = sorted({t for s in unique_tiers_sets for t in s})

    payload = {
        "schema": "energydecision.post_arxiv_a_oracle_mi_diagnostics.v1",
        "n_cells": len(cells),
        "cells_converged": len(converged),
        "cells_not_converged": len(nonconverged),
        "nonconverged_cells": sorted(c["cell"] for c in nonconverged),
        "convergence_by_battery": {
            b: {
                "n": sum(1 for c in cells if c["battery"] == b),
                "converged": sum(
                    1 for c in cells if c["battery"] == b and c.get("corrected_mi_converged")
                ),
                "nonconverged": sum(
                    1 for c in cells if c["battery"] == b and c.get("corrected_mi_converged") is False
                ),
            }
            for b in ("small", "hornsdale", "torrens")
        },
        "legacy_mi_ratio_to_pt": {
            "min": float(min(legacy_ratios)),
            "max": float(max(legacy_ratios)),
            "n_exceeds_100pct": int(sum(1 for v in legacy_ratios if v > 1.0)),
            "cells": {
                c["cell"]: c.get("legacy_mi_ratio_to_pt") for c in cells
            },
        },
        "corrected_mi_ratio_to_pt": {
            "min": float(min(corrected_ratios)),
            "max": float(max(corrected_ratios)),
            "n_exceeds_100pct": int(sum(1 for v in corrected_ratios if v > 1.0)),
            "cells": {
                c["cell"]: c.get("corrected_mi_ratio_to_pt") for c in cells
            },
        },
        "corrected_mi_nonconverged_max_ratio_to_pt": (
            float(max(c["corrected_mi_ratio_to_pt"] for c in nonconverged))
            if nonconverged else None
        ),
        "corrected_mi_converged_max_ratio_to_pt": (
            float(max(c["corrected_mi_ratio_to_pt"] for c in converged)) if converged else None
        ),
        "supply_curve_granularity": {
            "points_per_interval_mean_range": [
                float(min(points_per_interval)), float(max(points_per_interval))
            ] if points_per_interval else None,
            "unique_cost_tiers_observed": multi_tier,
            "max_adjacent_cost_gap": float(max(max_gaps)),
            "max_cumulative_mw_step": float(max(max_cum_steps)),
            "monotonicity_violations_total": int(sum(
                c["supply_curve_diagnostics"]["monotonic_cost_violations"]
                + c["supply_curve_diagnostics"]["monotonic_cum_violations"]
                for c in cells
            )),
        },
        "mean_endpoint_clip_rate_corrected": float(np.mean([
            c["corrected_mi_endpoint_clip_rate"] for c in cells
            if c.get("corrected_mi_endpoint_clip_rate") is not None
        ])),
        "cells": [
            {
                k: c.get(k)
                for k in (
                    "cell", "scenario", "battery", "battery_capacity_mwh",
                    "battery_max_flow_mw", "n_intervals", "pt_profit",
                    "legacy_mi_profit", "legacy_mi_ratio_to_pt",
                    "corrected_mi_profit", "corrected_mi_ratio_to_pt",
                    "corrected_mi_converged", "corrected_mi_iterations",
                    "corrected_mi_price_residual", "corrected_mi_price_residual_relative",
                    "corrected_mi_endpoint_clip_rate", "corrected_mi_tracks_pt",
                )
            }
            for c in cells
        ],
    }
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    csv_path = out.parent / "oracle_mi_diagnostics.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "cell", "battery", "capacity_mwh", "max_flow_mw", "pt_profit",
            "legacy_mi_profit", "legacy_ratio_to_pt", "corrected_mi_profit",
            "corrected_ratio_to_pt", "converged", "iterations",
            "price_residual", "price_residual_relative", "endpoint_clip_rate",
            "tracks_pt",
        ])
        for c in cells:
            writer.writerow([
                c["cell"], c["battery"], c["battery_capacity_mwh"],
                c["battery_max_flow_mw"], c["pt_profit"],
                c["legacy_mi_profit"], c["legacy_mi_ratio_to_pt"],
                c["corrected_mi_profit"], c["corrected_mi_ratio_to_pt"],
                c["corrected_mi_converged"], c["corrected_mi_iterations"],
                c["corrected_mi_price_residual"], c["corrected_mi_price_residual_relative"],
                c["corrected_mi_endpoint_clip_rate"], c["corrected_mi_tracks_pt"],
            ])
    print(
        f"Oracle_MI: {payload['cells_converged']}/{payload['n_cells']} converged; "
        f"legacy ratios {payload['legacy_mi_ratio_to_pt']['min']:.3f}-"
        f"{payload['legacy_mi_ratio_to_pt']['max']:.3f}; "
        f"corrected ratios {payload['corrected_mi_ratio_to_pt']['min']:.3f}-"
        f"{payload['corrected_mi_ratio_to_pt']['max']:.3f}"
    )
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
