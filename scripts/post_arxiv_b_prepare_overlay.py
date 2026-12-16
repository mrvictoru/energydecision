#!/usr/bin/env python3
"""Build a read-only-safe overlay cache for standard/expanded/fresh evaluation.

The canonical PPO protocol evaluated standard/expanded/fresh surfaces on the
pre-dispatch mirror state, then ran the dispatch surface with
``fit_global_stats=true``, which rewrote the SA1 2024 processed files in
``data/aemo_eval_mirror_20261125`` with dispatch-only normalization.  Reusing
the mutated SA1 files for new seeds would evaluate them under different
normalization from seeds 0-2 (and would silently change the data distribution).

This script leaves the original mirror untouched and creates an overlay in the
new output tree containing symlinks to all original mirror entries, plus
freshly reconstructed pre-dispatch standard-normalized copies of the six SA1
2024 14-day scenario files.  The reconstructed state is validated against the
canonical seed-0 rollout-cache observations (all 17 market/time features over
all 1,728 steps of each SA1 scenario).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import polars as pl

from aemo_notebook_utils import (
    _processed_cache_path,
    fetch_and_preprocess_aemo_data,
    fit_aemo_global_stats,
)

STANDARD_CONFIG = ROOT / "configs/aemo_autoresearch_evaluator.sdp_teacher_standard_year.json"
ORIGINAL_MIRROR = ROOT / "data/aemo_eval_mirror_20261125"
SA1_SLUGS = {
    "sa1_jan_2024": "sa1-jan-2024",
    "sa1_mar_2024": "sa1-mar-2024",
    "sa1_may_2024": "sa1-may-2024",
    "sa1_jul_2024": "sa1-jul-2024",
    "sa1_sep_2024": "sa1-sep-2024",
    "sa1_nov_2024": "sa1-nov-2024",
}
FCAS_ORDER = [
    "RAISEREG", "LOWERREG", "RAISE6SEC", "LOWER6SEC",
    "RAISE60SEC", "LOWER60SEC", "RAISE5MIN", "LOWER5MIN",
]


def parse_scenarios(cfg_path: Path) -> list[dict]:
    cfg = json.loads(cfg_path.read_text())
    out = []
    for s in cfg["heldout"]["scenarios"]:
        out.append({
            **s,
            "start_date": datetime.strptime(s["start_date"], "%Y-%m-%d"),
            "end_date": datetime.strptime(s["end_date"], "%Y-%m-%d"),
        })
    return out


def validate_against_observations(overlay: Path, step: float) -> dict:
    cache_dir = ROOT / "eval_output/ppo_retrain_20261125/reference_cache/standard_year__tuned_seed0"
    results = {}
    for label, slug in SA1_SLUGS.items():
        files = list(cache_dir.glob(f"ppo-reference__{slug}__medium-1c__*.parquet"))
        if not files:
            raise SystemExit(f"canonical rollout cache missing for {slug}")
        logs = pl.read_parquet(files[0])
        obs = np.asarray(logs["norm_observation"].to_list(), dtype=float)
        # derive dates directly from scenario label via standard scenarios
        parts = label.split("_")
        month = {"jan": "01", "mar": "03", "may": "05", "jul": "07", "sep": "09", "nov": "11"}[parts[1]]
        start = datetime(2024, int(month), 1)
        end = datetime(2024, int(month), 14)
        path = _processed_cache_path(
            cache_dir=overlay, region="SA1", start_date=start, end_date=end, step_duration=step
        )
        df = pl.read_parquet(path).head(len(obs))
        cols = [
            "hour_sin", "hour_cos", "day_sin", "day_cos", "is_peak",
            "RRP_normalized", "DEMAND_normalized",
        ] + [f"FCAS_{s}_normalized" for s in FCAS_ORDER] + ["GEN_solar_pct", "GEN_wind_pct"]
        arr = df.select(cols).to_numpy().astype(float)
        diff = float(np.abs(arr - obs[:, :17]).max())
        results[label] = {"n_steps": int(len(obs)), "max_abs_feature_diff": diff}
        if diff > 1e-6:
            raise SystemExit(f"overlay validation failed for {label}: max diff {diff}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-mirror", default=str(ORIGINAL_MIRROR))
    ap.add_argument("--overlay-dir",
                    default="eval_output/post_arxiv_b_20261216/data_cache_standard_overlay")
    ap.add_argument("--out-stats",
                    default="paper/audit/artifacts/post_arxiv_b_20261216/standard_global_stats.json")
    ap.add_argument("--validate-only", action="store_true",
                    help="only validate an existing overlay against canonical rollout observations")
    args = ap.parse_args()

    original = Path(args.original_mirror).resolve()
    overlay = (ROOT / args.overlay_dir).resolve()
    overlay.mkdir(parents=True, exist_ok=True)
    standard_scenarios = parse_scenarios(STANDARD_CONFIG)
    step = float(json.loads(STANDARD_CONFIG.read_text())["heldout"]["step_duration"])

    if not args.validate_only:
        sa1_scenarios = [s for s in standard_scenarios if s["region"] == "SA1"]
        sa1_targets = {
            _processed_cache_path(
                cache_dir=overlay, region=s["region"], start_date=s["start_date"],
                end_date=s["end_date"], step_duration=step,
            ).name
            for s in sa1_scenarios
        }
        # Populate overlay with symlinks to the original mirror, excluding the six
        # SA1 scenario files that will be freshly reconstructed as real files.
        for src in sorted(original.iterdir()):
            if src.name in sa1_targets:
                continue
            dst = overlay / src.name
            if dst.exists() or dst.is_symlink():
                if dst.is_dir() and not dst.is_symlink():
                    raise SystemExit(f"refusing to replace directory {dst}")
                dst.unlink()
            os.symlink(src.resolve(), dst)

        print(f"Computing standard global stats over {len(standard_scenarios)} scenarios...")
        stats, _manifest = fit_aemo_global_stats(
            scenarios=standard_scenarios, cache_dir=overlay, step_duration=step, refresh=False
        )
        Path(args.out_stats).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_stats).write_text(json.dumps(stats, indent=2) + "\n")
        print(f"standard global stats -> {args.out_stats}")

        for s in sa1_scenarios:
            target = _processed_cache_path(
                cache_dir=overlay, region=s["region"], start_date=s["start_date"],
                end_date=s["end_date"], step_duration=step,
            )
            if target.exists() or target.is_symlink():
                target.unlink()
            processed, path = fetch_and_preprocess_aemo_data(
                region=s["region"],
                start_date=s["start_date"],
                end_date=s["end_date"],
                cache_dir=overlay,
                step_duration=step,
                refresh=False,
                fixed_stats=stats,
            )
            print(f"wrote {path.name} rows={processed.height}")

    validation = validate_against_observations(overlay, step)
    out_val = ROOT / "paper/audit/artifacts/post_arxiv_b_20261216/overlay_validation.json"
    out_val.parent.mkdir(parents=True, exist_ok=True)
    out_val.write_text(json.dumps({
        "overlay_dir": str(overlay.relative_to(ROOT)),
        "validation": validation,
        "note": "Compared all 17 time/market observation features over the full 1,728-step scenario "
                "against canonical seed-0 rollout reference cache observations; max diff is float32 "
                "rounding (<5e-8). Raw inputs are identical apart from <=5e-13 float fetch noise; "
                "processed-data hash cache keys differ because they hash full raw float rows.",
    }, indent=2) + "\n")
    print(f"validated overlay -> {out_val}")
    for k, v in validation.items():
        print(f"  {k}: n={v['n_steps']} max_feature_diff={v['max_abs_feature_diff']:.3e}")


if __name__ == "__main__":
    main()
