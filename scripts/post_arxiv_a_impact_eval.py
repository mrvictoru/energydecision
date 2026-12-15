#!/usr/bin/env python3
"""Post-submission Priority-A impact runner (TASKS 3.1/3.2/3.4).

Same nine-cell market-impact surface as scripts/phase3_impact_eval.py:
  3 scenarios (SA1 Oct/Nov 2024, VIC1 Oct 2024)
  x 3 batteries (8 MWh/30 MW, 194 MWh/150 MW, 250 MWh/250 MW)
  x full_fcas (9-D) action protocol, real_world LFP degradation, 13-day episodes.

Unlike phase3_impact_eval.py this runner:
  * writes only to a caller-supplied fresh output directory (never canonical);
  * records per-cell profit/energy/FCAS/degradation plus over-trading metrics
    (charge/discharge MWh, equivalent full cycles, peak/mean power, SOC range);
  * supports explicit state-dependent j_t_soc, constant prompts, fixed vs
    reward-decay prompt updates, corrected PPO seeds, and an Oracle_PT replay;
  * is shardable/resumable per cell so several workers can evaluate cells in
    parallel (each cell is written as its own small JSON file).

Usage (inside Distrobox, repo root):
  python3 scripts/post_arxiv_a_impact_eval.py --prepare-cache

  python3 scripts/post_arxiv_a_impact_eval.py \
    --out-dir eval_output/post_arxiv_a_20261215/impact_cells \
    --dt-spec "j_t_soc,0.0,fixed,jtsoc" \
    --dt-spec "constant,0.0,reward_decay,const_rtg0.0_decay" \
    --dt-spec "constant,0.0,fixed,const_rtg0.0_fixed" \
    --dt-spec "constant,-5.0,reward_decay,const_rtg-5.0_decay" \
    ... \
    --ppo-tags tuned_seed0 tuned_seed1 tuned_seed2 --run-oracle
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

DT_CHECKPOINT = ROOT / "models" / "aemo" / "dt" / "aemo_dt_sdp_jtsoc_v2cal.pt"
DT_CONFIG = ROOT / "models" / "aemo" / "dt" / "aemo_dt_sdp_jtsoc_v2cal_model_kwargs.json"
PPO_DIR = ROOT / "models" / "aemo_sb3" / "ppo_retrain_20261125"
CANONICAL_RESULTS = ROOT / "eval_output" / "phase3_impact" / "results.json"


def _now() -> float:
    return time.perf_counter()


def _safe_label(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    return cleaned.strip("_") or "label"


def _prepare_scenarios(cache_dir: Path) -> dict[str, dict[str, Any]]:
    import phase3_impact_eval as p3

    cache_dir.mkdir(parents=True, exist_ok=True)
    scenario_data: dict[str, dict[str, Any]] = {}
    for label, region, start_str, end_str in p3.SCENARIOS:
        cache_file = cache_dir / f"{label}.pkl"
        if cache_file.exists():
            with cache_file.open("rb") as fh:
                scenario_data[label] = pickle.load(fh)
            print(f"scenario {label}: cache hit")
            continue
        start = datetime.strptime(start_str, "%Y-%m-%d")
        end = datetime.strptime(end_str, "%Y-%m-%d")
        print(f"scenario {label}: building ...", flush=True)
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
        scenario_data[label] = entry
        print(f"scenario {label}: built", flush=True)
    return scenario_data


def _metrics_from_infos(
    infos: list[dict],
    *,
    capacity_mwh: float,
    step_h: float,
    elapsed_s: float,
) -> dict[str, Any]:
    energy = fcas = deg = 0.0
    charge = discharge = 0.0
    max_abs_power = 0.0
    soc_vals: list[float] = []
    for info in infos:
        energy += float(info.get("energy_revenue", 0.0))
        fcas += float(info.get("fcas_revenue", 0.0))
        deg += float(info.get("degradation_cost", 0.0))
        ae = float(info.get("actual_energy", 0.0) or 0.0)
        if ae > 0:
            charge += ae
        elif ae < 0:
            discharge += -ae
        if step_h > 0:
            max_abs_power = max(max_abs_power, abs(ae) / step_h)
        if "battery_soc" in info:
            soc_vals.append(float(info["battery_soc"]))
    steps = len(infos)
    abs_energy = charge + discharge
    mean_abs_power = (abs_energy / (steps * step_h)) if steps > 0 and step_h > 0 else 0.0
    efc_discharge = discharge / capacity_mwh if capacity_mwh > 0 else float("nan")
    efc_throughput = abs_energy / capacity_mwh if capacity_mwh > 0 else float("nan")
    return {
        "profit": energy + fcas - deg,
        "energy": energy,
        "fcas": fcas,
        "deg": deg,
        "steps": steps,
        "time_s": elapsed_s,
        "total_charge_mwh": charge,
        "total_discharge_mwh": discharge,
        "total_abs_energy_mwh": abs_energy,
        "equivalent_full_cycles_discharge": efc_discharge,
        "equivalent_full_cycles_throughput": efc_throughput,
        "mean_abs_power_mw": mean_abs_power,
        "max_abs_power_mw": max_abs_power,
        "soc_min_mwh": min(soc_vals) if soc_vals else None,
        "soc_max_mwh": max(soc_vals) if soc_vals else None,
        "soc_end_mwh": soc_vals[-1] if soc_vals else None,
    }


def _make_env(entry: dict[str, Any], battery: dict[str, Any]):
    from AEMOBatteryEnv import AEMOBatteryTradingEnv

    processed = entry["processed"]
    return AEMOBatteryTradingEnv(
        aemo_data=processed,
        battery_capacity=battery["capacity"],
        max_battery_flow=battery["max_flow"],
        step_duration=battery["step_h"],
        init_battery_level=battery["init_soc"],
        max_step=processed.shape[0],
        action_mode="full_fcas",
        degradation_mode="real_world",
        degradation_chemistry="LFP",
        degradation_temperature=30.0,
        random_episode_start=False,
        impact_model="piecewise_merit_order",
        impact_intensity=1.0,
        supply_curves=entry["curves"],
        fcas_depth=entry["depth"],
    )


def _load_dt(device: str):
    from aemo_dt_hf import load_model_kwargs
    from decision_transformer import DecisionTransformer

    kwargs = load_model_kwargs(str(DT_CONFIG))
    init_keys = {
        "state_dim", "act_dim", "n_block", "h_dim", "context_len", "n_heads",
        "drop_p", "max_timestep", "rope_enabled", "rope_max_position", "rope_base",
        "n_kv_heads", "qk_norm", "tie_weights", "action_head_mode",
    }
    init = {k: v for k, v in kwargs.items() if k in init_keys}
    model = DecisionTransformer(**init)
    state = torch.load(str(DT_CHECKPOINT), map_location=device, weights_only=False)
    model.load_from_checkpoint(state)
    meta_path = Path(str(DT_CHECKPOINT) + ".meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("return_scale") is not None:
            model.return_scale = float(meta["return_scale"])
    model.to(device).eval()
    if int(model.act_dim) != 9:
        raise RuntimeError(f"DT act_dim={model.act_dim}, expected 9 for full_fcas")
    return model


def _load_ppo(path: Path, device: str):
    from aemo_notebook_utils import get_sb3_model_class

    PPO = get_sb3_model_class("PPO")
    model = PPO.load(str(path), device=device)
    action_shape = tuple(getattr(model.action_space, "shape", ()))
    if action_shape != (9,):
        raise RuntimeError(f"{path}: PPO action_space={action_shape}, expected (9,)")
    return model


def _run_ppo(env, model) -> tuple[list[dict], float]:
    t0 = _now()
    env.reset()
    infos: list[dict] = []
    done = False
    while not done:
        obs = env._get_observation()
        act, _ = model.predict(obs, deterministic=True)
        if isinstance(act, np.ndarray) and act.ndim > 1:
            act = act.flatten()
        _obs, _reward, done, _truncated, info = env.step(act)
        infos.append(info)
    return infos, _now() - t0


def _parse_dt_specs(values: list[str]) -> list[dict[str, Any]]:
    specs = []
    for raw in values:
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 4:
            raise SystemExit(
                f"bad --dt-spec {raw!r}; expected rtg_mode,rtg_value,rtg_update_mode,label"
            )
        mode, rtg, update, label = parts
        if mode not in {"constant", "j_t_soc", "auto"}:
            raise SystemExit(f"bad rtg_mode {mode!r}")
        if update not in {"fixed", "reward_decay"}:
            raise SystemExit(f"bad rtg_update_mode {update!r}")
        specs.append(
            {
                "rtg_mode": mode,
                "rtg_value": float(rtg),
                "rtg_update_mode": update,
                "label": _safe_label(label),
            }
        )
    return specs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--scenario-cache", default="/tmp/scenario_cache")
    ap.add_argument("--prepare-cache", action="store_true")
    ap.add_argument("--dt-spec", action="append", default=[],
                    help="rtg_mode,rtg_value,rtg_update_mode,label (repeatable)")
    ap.add_argument("--ppo-tags", nargs="*", default=[],
                    help="PPO retrain seed tags, e.g. tuned_seed0 tuned_seed1 tuned_seed2")
    ap.add_argument("--run-oracle", action="store_true")
    ap.add_argument("--run-fcas-rule", action="store_true")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only-scenario", action="append", default=[])
    ap.add_argument("--only-battery", action="append", default=[])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cache_dir = Path(args.scenario_cache)
    scenario_data = _prepare_scenarios(cache_dir)
    if args.prepare_cache:
        print("scenario cache ready")
        return 0
    if not args.out_dir:
        raise SystemExit("--out-dir is required unless --prepare-cache is used")

    out_dir = Path(args.out_dir)
    if out_dir.resolve() == CANONICAL_RESULTS.parent.resolve() or str(out_dir.resolve()).startswith(
        str((ROOT / "eval_output" / "phase3_impact").resolve())
    ):
        raise SystemExit("refusing to write into canonical eval_output/phase3_impact")
    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)

    import phase3_impact_eval as p3

    scenarios = [
        tuple(s) for s in p3.SCENARIOS
        if not args.only_scenario or s[0] in set(args.only_scenario)
    ]
    batteries = [
        dict(b) for b in p3.BATTERIES
        if not args.only_battery or b["name"] in set(args.only_battery)
    ]
    if not scenarios or not batteries:
        raise SystemExit("no scenarios/batteries selected")

    dt_specs = _parse_dt_specs(args.dt_spec)
    tasks: list[dict[str, Any]] = []
    for battery in batteries:
        for label, _region, _start, _end in scenarios:
            for spec in dt_specs:
                tasks.append({"kind": "dt", "spec": spec, "battery": battery, "scenario": label})
            for tag in args.ppo_tags:
                tasks.append({"kind": "ppo", "tag": tag, "battery": battery, "scenario": label})
            if args.run_oracle:
                tasks.append({"kind": "oracle", "battery": battery, "scenario": label})
            if args.run_fcas_rule:
                tasks.append({"kind": "fcas_rule", "battery": battery, "scenario": label})

    tasks = [t for i, t in enumerate(tasks) if i % args.num_shards == args.shard_index]
    print(
        f"shard {args.shard_index}/{args.num_shards}: {len(tasks)} tasks, "
        f"device={args.device}, out={out_dir}",
        flush=True,
    )

    dt_model = None
    ppo_models: dict[str, Any] = {}

    def task_label(task: dict[str, Any]) -> str:
        b = task["battery"]["name"]
        s = task["scenario"]
        if task["kind"] == "dt":
            return f"dt_{task['spec']['label']}__{b}__{s}"
        if task["kind"] == "ppo":
            return f"ppo_{task['tag']}__{b}__{s}"
        return f"{task['kind']}__{b}__{s}"

    for task in tasks:
        lab = task_label(task)
        out_path = cells_dir / f"{lab}.json"
        if out_path.is_file():
            print(f"skip existing {lab}", flush=True)
            continue
        battery = task["battery"]
        entry = scenario_data[task["scenario"]]
        capacity = float(battery["capacity"])
        step_h = float(battery["step_h"])
        env = _make_env(entry, battery)
        if tuple(env.action_space.shape) != (9,):
            raise RuntimeError(f"env action_space={env.action_space.shape}, expected (9,)")
        record: dict[str, Any] = {
            "label": lab,
            "task_kind": task["kind"],
            "scenario": task["scenario"],
            "battery": battery["name"],
            "battery_capacity_mwh": capacity,
            "battery_max_flow_mw": float(battery["max_flow"]),
            "battery_init_soc_mwh": float(battery["init_soc"]),
            "step_h": step_h,
            "n_intervals": int(entry["processed"].shape[0]),
            "action_mode": "full_fcas",
            "action_dim": 9,
            "impact_model": "piecewise_merit_order",
            "impact_intensity": 1.0,
        }
        try:
            if task["kind"] == "dt":
                spec = task["spec"]
                if dt_model is None:
                    dt_model = _load_dt(args.device)
                from decision import AEMOAgent

                agent = AEMOAgent(
                    env,
                    algorithm="dt",
                    model=dt_model,
                    rtg_value=float(spec["rtg_value"]),
                    rtg_mode=spec["rtg_mode"],
                    rtg_update_mode=spec["rtg_update_mode"],
                )
                t0 = _now()
                episode_df, _ = agent.run_episode()
                elapsed = _now() - t0
                infos = episode_df["info"].to_list()
                record.update(
                    {
                        "policy_label": spec["label"],
                        "rtg_mode_requested": spec["rtg_mode"],
                        "rtg_mode_resolved": agent.rtg_mode,
                        "rtg_value": float(spec["rtg_value"]),
                        "rtg_update_mode": spec["rtg_update_mode"],
                        "checkpoint": str(DT_CHECKPOINT.relative_to(ROOT)),
                        "seed_tag": None,
                    }
                )
            elif task["kind"] == "ppo":
                tag = task["tag"]
                if tag not in ppo_models:
                    path = PPO_DIR / f"{tag}_4003k.zip"
                    if not path.is_file():
                        raise FileNotFoundError(f"PPO checkpoint not found: {path}")
                    ppo_models[tag] = _load_ppo(path, args.device)
                infos, elapsed = _run_ppo(env, ppo_models[tag])
                record.update(
                    {
                        "policy_label": f"ppo_{tag}",
                        "rtg_mode_requested": None,
                        "rtg_mode_resolved": None,
                        "rtg_value": None,
                        "rtg_update_mode": None,
                        "checkpoint": str((PPO_DIR / f"{tag}_4003k.zip").relative_to(ROOT)),
                        "seed_tag": tag,
                    }
                )
            elif task["kind"] in {"oracle", "fcas_rule"}:
                from decision import AEMOAgent

                algo = "aemo_oracle" if task["kind"] == "oracle" else "fcas_rule"
                agent = AEMOAgent(env, algorithm=algo)
                t0 = _now()
                episode_df, _ = agent.run_episode()
                elapsed = _now() - t0
                infos = episode_df["info"].to_list()
                record.update(
                    {
                        "policy_label": task["kind"],
                        "rtg_mode_requested": None,
                        "rtg_mode_resolved": None,
                        "rtg_value": None,
                        "rtg_update_mode": None,
                        "checkpoint": None,
                        "seed_tag": None,
                    }
                )
            else:
                raise ValueError(task["kind"])

            metrics = _metrics_from_infos(
                infos, capacity_mwh=capacity, step_h=step_h, elapsed_s=elapsed
            )
            record.update(metrics)
            record["status"] = "ok"
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"ERROR {lab}: {record['error']}", flush=True)
        finally:
            try:
                del env
            except Exception:
                pass

        out_path.write_text(json.dumps(record, indent=2) + "\n")
        if record.get("status") == "ok":
            print(
                f"{lab}: profit=${record['profit']:,.0f} "
                f"E=${record['energy']:,.0f} F=${record['fcas']:,.0f} "
                f"deg=${record['deg']:,.0f} efc={record['equivalent_full_cycles_discharge']:.2f} "
                f"({record['time_s']:.1f}s)",
                flush=True,
            )
        if record.get("status") == "error":
            # Do not silently continue with a broken checkpoint/input.
            raise SystemExit(1)

    print(f"shard {args.shard_index} complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
