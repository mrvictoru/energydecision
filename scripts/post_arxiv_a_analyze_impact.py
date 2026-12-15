#!/usr/bin/env python3
"""Analyse post-submission nine-cell impact runner outputs (TASKS 3.1/3.2/3.4).

Reads per-cell JSON files written by scripts/post_arxiv_a_impact_eval.py and
produces a compact results.json plus CSV summaries with:
  * per-policy aggregate and per-battery/per-cell metrics (profit, energy, FCAS,
    degradation, charge/discharge, equivalent full cycles, over-trading);
  * paired cell-level differences vs PPO seed mean / individual PPO seeds,
    bootstrap 95% CIs, cell wins, Wilcoxon p, ratio of means;
  * near-zero constant-RTG sweep behaviour with an explicit in-sample label,
    plus leave-one-scenario-out (LOSO) selection as a small OOS diagnostic;
  * fixed-vs-reward-decay RTG comparisons by RTG value, battery and cell;
  * state-dependent j_t_soc vs constant rtg0.0 over-trading comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
BATTERIES = ("small", "hornsdale", "torrens")
SCENARIOS = ("sa1_oct_2024", "sa1_nov_2024", "vic1_oct_2024")
METRICS = (
    "profit", "energy", "fcas", "deg", "steps",
    "total_charge_mwh", "total_discharge_mwh", "total_abs_energy_mwh",
    "equivalent_full_cycles_discharge", "equivalent_full_cycles_throughput",
    "mean_abs_power_mw", "max_abs_power_mw",
)
SUM_METRICS = (
    "profit", "energy", "fcas", "deg",
    "total_charge_mwh", "total_discharge_mwh", "total_abs_energy_mwh",
)


def _bootstrap(values: np.ndarray, n_boot: int, seed: int) -> list[float]:
    vals = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_stats(a: dict[tuple[str, str], dict], b: dict[tuple[str, str], dict],
                  *, n_boot: int, seed: int) -> dict:
    keys = sorted(set(a) & set(b))
    if not keys or set(a) != set(b):
        raise ValueError("cell key mismatch")
    av = np.array([a[k]["profit"] for k in keys], dtype=float)
    bv = np.array([b[k]["profit"] for k in keys], dtype=float)
    diffs = av - bv
    lo, hi = _bootstrap(diffs, n_boot, seed)
    nonzero = diffs[diffs != 0]
    wp = None
    if nonzero.size >= 1 and not np.all(nonzero == nonzero[0]):
        try:
            wp = float(stats.wilcoxon(diffs).pvalue)
        except ValueError:
            wp = None
    by_battery = {}
    for battery in BATTERIES:
        ix = [i for i, k in enumerate(keys) if k[0] == battery]
        if not ix:
            continue
        by_battery[battery] = {
            "n": len(ix),
            "a_mean_unrounded": float(av[ix].mean()),
            "b_mean_unrounded": float(bv[ix].mean()),
            "diff_mean_unrounded": float(diffs[ix].mean()),
            "diff_ci_95": _bootstrap(diffs[ix], n_boot, seed),
            "ratio_of_means": float(av[ix].mean() / bv[ix].mean()),
            "cell_wins_a": int((diffs[ix] > 0).sum()),
            "cell_win_rate_a": float((diffs[ix] > 0).mean()),
            "a_mean_efc_discharge": float(np.mean([
                a[keys[i]]["equivalent_full_cycles_discharge"] for i in ix
            ])),
            "b_mean_efc_discharge": float(np.mean([
                b[keys[i]]["equivalent_full_cycles_discharge"] for i in ix
            ])),
            "a_mean_deg": float(np.mean([a[keys[i]]["deg"] for i in ix])),
            "b_mean_deg": float(np.mean([b[keys[i]]["deg"] for i in ix])),
        }
    return {
        "n_cells": len(keys),
        "a_mean_profit_unrounded": float(av.mean()),
        "b_mean_profit_unrounded": float(bv.mean()),
        "a_sum_profit_unrounded": float(av.sum()),
        "b_sum_profit_unrounded": float(bv.sum()),
        "ratio_of_means": float(av.mean() / bv.mean()),
        "diff_mean_unrounded": float(diffs.mean()),
        "diff_ci_95": [float(lo), float(hi)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "cell_wins_a": int((diffs > 0).sum()),
        "cell_win_rate_a": float((diffs > 0).mean()),
        "wilcoxon_p": wp,
        "by_battery": by_battery,
        "cells": [
            {
                "battery": k[0],
                "scenario": k[1],
                "a_profit": float(a[k]["profit"]),
                "b_profit": float(b[k]["profit"]),
                "diff": float(a[k]["profit"] - b[k]["profit"]),
                "a_wins": bool(a[k]["profit"] > b[k]["profit"]),
                "a_efc_discharge": float(a[k]["equivalent_full_cycles_discharge"]),
                "b_efc_discharge": float(b[k]["equivalent_full_cycles_discharge"]),
                "a_deg": float(a[k]["deg"]),
                "b_deg": float(b[k]["deg"]),
            }
            for k in keys
        ],
    }


def summarize_policy(records: dict[tuple[str, str], dict]) -> dict:
    out: dict = {"n_cells": len(records)}
    for metric in METRICS:
        vals = [r[metric] for r in records.values() if r.get(metric) is not None]
        if not vals:
            continue
        out[f"{metric}_mean_unrounded"] = float(np.mean(vals))
        out[f"{metric}_mean_rounded"] = round(float(np.mean(vals)))
        if metric in SUM_METRICS:
            out[f"{metric}_sum_unrounded"] = float(np.sum(vals))
    out["by_battery"] = {}
    out["by_scenario"] = {}
    for battery in BATTERIES:
        rows = [r for (b, _s), r in records.items() if b == battery]
        if not rows:
            continue
        out["by_battery"][battery] = {
            "n_cells": len(rows),
            "profit_sum": float(sum(r["profit"] for r in rows)),
            "profit_mean": float(np.mean([r["profit"] for r in rows])),
            "deg_sum": float(sum(r["deg"] for r in rows)),
            "efc_discharge_mean": float(np.mean([r["equivalent_full_cycles_discharge"] for r in rows])),
            "charge_mwh_sum": float(sum(r["total_charge_mwh"] for r in rows)),
            "discharge_mwh_sum": float(sum(r["total_discharge_mwh"] for r in rows)),
        }
    for scenario in SCENARIOS:
        rows = [r for (_b, s), r in records.items() if s == scenario]
        if not rows:
            continue
        out["by_scenario"][scenario] = {
            "n_cells": len(rows),
            "profit_sum": float(sum(r["profit"] for r in rows)),
            "deg_sum": float(sum(r["deg"] for r in rows)),
        }
    out["cells"] = [
        {
            "battery": k[0], "scenario": k[1],
            **{m: float(records[k][m]) for m in METRICS if records[k].get(m) is not None},
        }
        for k in sorted(records)
    ]
    return out


def parse_rtg_label(label: str) -> tuple[float, str] | None:
    m = re.match(r"^dt_const_rtg(-?[\d.]+)_(decay|fixed)$", label)
    if not m:
        return None
    return float(m.group(1)), m.group(2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cells_dir = Path(args.cells_dir)
    by_label: dict[str, dict[tuple[str, str], dict]] = defaultdict(dict)
    task_kind: dict[str, str] = {}
    for path in sorted(cells_dir.glob("*.json")):
        rec = json.loads(path.read_text())
        if rec.get("status") != "ok":
            continue
        kind = rec["task_kind"]
        policy_label = str(rec.get("policy_label") or rec["label"])
        if kind == "dt":
            label = policy_label if policy_label.startswith("dt_") else f"dt_{policy_label}"
        else:
            label = policy_label
        key = (rec["battery"], rec["scenario"])
        by_label[label][key] = rec
        task_kind[label] = kind
    if not by_label:
        raise SystemExit(f"no OK cell records in {cells_dir}")

    policies = {}
    for label, recs in sorted(by_label.items()):
        policies[label] = {
            "task_kind": task_kind.get(label),
            "n_cells": len(recs),
            "strategy_meta": {
                "rtg_mode_requested": next(iter(recs.values())).get("rtg_mode_requested"),
                "rtg_mode_resolved": next(iter(recs.values())).get("rtg_mode_resolved"),
                "rtg_value": next(iter(recs.values())).get("rtg_value"),
                "rtg_update_mode": next(iter(recs.values())).get("rtg_update_mode"),
                "checkpoint": next(iter(recs.values())).get("checkpoint"),
            },
            **summarize_policy(recs),
        }

    ppo_tags = sorted({
        r.get("seed_tag") for recs in by_label.values()
        for r in recs.values() if r.get("task_kind") == "ppo" and r.get("seed_tag")
    })
    ppo_seed_records: dict[str, dict[tuple[str, str], dict]] = {}
    for tag in ppo_tags:
        label = f"ppo_{tag}"
        if label in by_label:
            ppo_seed_records[tag] = by_label[label]
    keys = sorted(next(iter(by_label.values())).keys())
    ppo_seed_mean: dict[tuple[str, str], dict] = {}
    if ppo_seed_records:
        if any(sorted(m) != keys for m in ppo_seed_records.values()):
            raise SystemExit("PPO seed cell key mismatch")
        for k in keys:
            row = {"battery": k[0], "scenario": k[1]}
            for m in METRICS:
                vals = [m_rec[k][m] for m_rec in ppo_seed_records.values() if m_rec[k].get(m) is not None]
                row[m] = float(np.mean(vals)) if vals else None
            ppo_seed_mean[k] = row
        by_label["ppo_seed_mean"] = ppo_seed_mean
        task_kind["ppo_seed_mean"] = "ppo_seed_mean"
        policies["ppo_seed_mean"] = {
            "task_kind": "ppo_seed_mean",
            "n_cells": len(ppo_seed_mean),
            "strategy_meta": {
                "seed_rule": "equal-weight mean across ppo_tuned_seed0/1/2 per cell",
                "seeds": ppo_tags,
            },
            **summarize_policy(ppo_seed_mean),
        }

    comparisons = {}
    def add_comp(name: str, a_label: str, b_label: str) -> None:
        if a_label in by_label and b_label in by_label:
            comparisons[name] = paired_stats(
                by_label[a_label], by_label[b_label], n_boot=args.boot, seed=args.seed
            )
            comparisons[name]["compared_labels"] = [a_label, b_label]

    dt_labels = sorted(l for l in by_label if task_kind.get(l) == "dt")
    for dt_label in dt_labels:
        if ppo_seed_mean:
            add_comp(f"{dt_label}__vs__ppo_seed_mean", dt_label, "ppo_seed_mean")
        for tag in ppo_tags:
            if f"ppo_{tag}" in by_label:
                add_comp(f"{dt_label}__vs__ppo_{tag}", dt_label, f"ppo_{tag}")
    if "dt_jtsoc" in by_label and "dt_const_rtg0.0_decay" in by_label:
        add_comp("jtsoc__vs__const_rtg0.0_decay", "dt_jtsoc", "dt_const_rtg0.0_decay")
    if "dt_jtsoc" in by_label and "dt_const_rtg0.0_fixed" in by_label:
        add_comp("jtsoc__vs__const_rtg0.0_fixed", "dt_jtsoc", "dt_const_rtg0.0_fixed")
    for dt_label in dt_labels:
        if dt_label != "dt_jtsoc" and "dt_jtsoc" in by_label:
            if dt_label.startswith("dt_const_"):
                add_comp(f"jtsoc__vs__{dt_label}", "dt_jtsoc", dt_label)

    # Constant RTG sweep (decay and fixed separated; fixed vs decay paired).
    rtg_sweep: dict[str, dict] = {"decay": {}, "fixed": {}}
    for label, recs in by_label.items():
        if task_kind.get(label) != "dt":
            continue
        parsed = parse_rtg_label(label)
        if parsed is None:
            continue
        rtg, update = parsed
        rtg_sweep[update][str(rtg)] = {
            "label": label,
            "mean_profit_unrounded": float(np.mean([r["profit"] for r in recs.values()])),
            "sum_profit_unrounded": float(np.sum([r["profit"] for r in recs.values()])),
            "mean_deg_unrounded": float(np.mean([r["deg"] for r in recs.values()])),
            "mean_efc_discharge": float(np.mean([
                r["equivalent_full_cycles_discharge"] for r in recs.values()
            ])),
            "mean_efc_throughput": float(np.mean([
                r["equivalent_full_cycles_throughput"] for r in recs.values()
            ])),
            "per_battery_mean_profit": {
                b: float(np.mean([r["profit"] for (bb, _s), r in recs.items() if bb == b]))
                for b in BATTERIES if any(bb == b for bb, _s in recs)
            },
            "per_cell_profit": {
                f"{b}|{s}": float(r["profit"]) for (b, s), r in sorted(recs.items())
            },
        }

    # In-sample selection vs tiny leave-one-scenario-out diagnostic.
    rtg_selection = {"scope_note": (
        "The 9-cell impact stress test has no separate validation split. The "
        "'in_sample_best' prompt is selected on the full test set and is a "
        "descriptive, selection-biased quantity; LOSO over 3 scenarios is a "
        "small exploratory OOS diagnostic, not an unbiased estimate."
    )}
    decay_sweep = rtg_sweep["decay"]
    if decay_sweep:
        best_rtg = max(decay_sweep, key=lambda r: decay_sweep[r]["mean_profit_unrounded"])
        rtg_selection["in_sample_best_decay_rtg"] = best_rtg
        rtg_selection["in_sample_best_decay_mean_profit"] = decay_sweep[best_rtg][
            "mean_profit_unrounded"
        ]
        if "0.0" in decay_sweep:
            rtg_selection["in_sample_gain_vs_rtg0.0"] = float(
                decay_sweep[best_rtg]["mean_profit_unrounded"]
                - decay_sweep["0.0"]["mean_profit_unrounded"]
            )
        folds = []
        for held_out in SCENARIOS:
            train_scores = {}
            for rtg, row in decay_sweep.items():
                train_vals = [
                    v for key, v in row["per_cell_profit"].items()
                    if not key.endswith(f"|{held_out}")
                ]
                if train_vals:
                    train_scores[rtg] = float(np.mean(train_vals))
            if not train_scores:
                continue
            chosen = max(train_scores, key=lambda r: train_scores[r])
            held_vals = [
                v for key, v in decay_sweep[chosen]["per_cell_profit"].items()
                if key.endswith(f"|{held_out}")
            ]
            rtg0_vals = [
                v for key, v in decay_sweep.get("0.0", {}).get("per_cell_profit", {}).items()
                if key.endswith(f"|{held_out}")
            ]
            folds.append({
                "held_out_scenario": held_out,
                "selected_rtg_on_other_scenarios": chosen,
                "held_out_mean_profit": float(np.mean(held_vals)),
                "rtg0.0_held_out_mean_profit": float(np.mean(rtg0_vals)) if rtg0_vals else None,
                "held_out_gain_vs_rtg0.0": (
                    float(np.mean(held_vals) - np.mean(rtg0_vals)) if rtg0_vals else None
                ),
            })
        if folds:
            rtg_selection["loso_folds"] = folds
            rtg_selection["loso_mean_gain_vs_rtg0.0"] = float(np.mean([
                f["held_out_gain_vs_rtg0.0"] for f in folds if f["held_out_gain_vs_rtg0.0"] is not None
            ]))
            rtg_selection["loso_selected_rtgs"] = [f["selected_rtg_on_other_scenarios"] for f in folds]

    # Fixed vs reward-decay paired comparisons for each shared RTG.
    fixed_vs_decay = {}
    for rtg in sorted(set(rtg_sweep["fixed"]) & set(rtg_sweep["decay"]), key=float):
        a_label = rtg_sweep["fixed"][rtg]["label"]
        b_label = rtg_sweep["decay"][rtg]["label"]
        fixed_vs_decay[rtg] = paired_stats(
            by_label[a_label], by_label[b_label],
            n_boot=args.boot, seed=args.seed,
        )
        fixed_vs_decay[rtg]["compared_labels"] = [a_label, b_label]
        fixed_vs_decay[rtg]["rtg_value"] = float(rtg)
        fixed_vs_decay[rtg]["seed_sensitivity_note"] = (
            "DT is deterministic; this is a single fixed trajectory per cell "
            "(no DT seed dimension). PPO seed-mean context is reported separately."
        )

    ppo_seed_sensitivity = {}
    if ppo_seed_records:
        for tag, recs in ppo_seed_records.items():
            ppo_seed_sensitivity[tag] = {
                "n_cells": len(recs),
                "sum_profit": float(sum(r["profit"] for r in recs.values())),
                "mean_profit": float(np.mean([r["profit"] for r in recs.values()])),
                "mean_efc_discharge": float(np.mean([
                    r["equivalent_full_cycles_discharge"] for r in recs.values()
                ])),
                "by_battery_sum_profit": {
                    b: float(sum(r["profit"] for (bb, s), r in recs.items() if bb == b))
                    for b in BATTERIES
                },
            }

    payload = {
        "schema": "energydecision.post_arxiv_a_impact_results.v1",
        "source_cells_dir": str(cells_dir),
        "n_boot": args.boot,
        "bootstrap_seed": args.seed,
        "policies": policies,
        "ppo_seed_sensitivity": ppo_seed_sensitivity,
        "comparisons": comparisons,
        "rtg_sweep": rtg_sweep,
        "rtg_selection_in_sample_vs_loso": rtg_selection,
        "fixed_vs_reward_decay_rtg": fixed_vs_decay,
    }
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")

    # Compact CSV of the RTG sweep cells.
    csv_path = out.parent / "rtg_sweep_cells.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "rtg_value", "update_mode", "battery", "scenario",
            "profit", "deg", "efc_discharge", "efc_throughput",
        ])
        for update, rows in rtg_sweep.items():
            for rtg, row in sorted(rows.items(), key=lambda kv: float(kv[0])):
                src = by_label[row["label"]]
                for (b, s), rec in sorted(src.items()):
                    writer.writerow([
                        rtg, update, b, s, rec["profit"], rec["deg"],
                        rec["equivalent_full_cycles_discharge"],
                        rec["equivalent_full_cycles_throughput"],
                    ])

    print(f"policies: {len(policies)}; comparisons: {len(comparisons)}")
    for name, c in comparisons.items():
        if name == "jtsoc__vs__const_rtg0.0_decay" or name.endswith("__vs__ppo_seed_mean") and (
            name.startswith("dt_jtsoc__") or name.startswith("dt_const_rtg0.0_decay__")
        ):
            print(
                f"  {name}: diff=${c['diff_mean_unrounded']:,.2f} "
                f"CI[{c['diff_ci_95'][0]:,.2f},{c['diff_ci_95'][1]:,.2f}] "
                f"wins={c['cell_wins_a']}/{c['n_cells']}"
            )
    if "in_sample_best_decay_rtg" in rtg_selection:
        print(
            f"  in-sample best decay RTG={rtg_selection['in_sample_best_decay_rtg']} "
            f"gain_vs_0={rtg_selection.get('in_sample_gain_vs_rtg0.0', 0):,.2f}; "
            f"LOSO mean gain={rtg_selection.get('loso_mean_gain_vs_rtg0.0')}"
        )
    for rtg, row in fixed_vs_decay.items():
        print(
            f"  fixed_vs_decay rtg={rtg}: diff=${row['diff_mean_unrounded']:,.2f} "
            f"CI[{row['diff_ci_95'][0]:,.2f},{row['diff_ci_95'][1]:,.2f}] "
            f"wins={row['cell_wins_a']}/{row['n_cells']}"
        )
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
