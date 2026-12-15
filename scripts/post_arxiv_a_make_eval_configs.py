#!/usr/bin/env python3
"""Generate fresh post-submission expanded-surface evaluator configs.

Copies the frozen canonical `sdp_teacher_expanded_full` scenario/battery/physics
manifest verbatim, changing only:
  * heldout.action_mode (default: multi_market; the canonical run is full_fcas);
  * heldout.cache_dir -> the read-only-safe 2026-11-25 data mirror;
  * reference_cache_dir -> a fresh directory under the caller's output root;
  * policies -> DT-only or one tuned-PPO-seed-only;
  * heldout.parallelize_candidate_dt / parallel_workers for the DT run.

Usage:
  python3 scripts/post_arxiv_a_make_eval_configs.py \
    --out-dir eval_output/post_arxiv_a_20261215/expanded_multi_market/configs \
    --action-mode multi_market
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "configs" / "aemo_autoresearch_evaluator.sdp_teacher_expanded_full.json"
SEEDS = ("tuned_seed0", "tuned_seed1", "tuned_seed2")
PPO_DIR = "models/aemo_sb3/ppo_retrain_20261125"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--action-mode", default="multi_market", choices=["multi_market", "full_fcas"])
    ap.add_argument("--cache-root", default=None,
                    help="Reference-cache root (default: sibling of configs under out-dir)")
    ap.add_argument("--data-cache", default="data/aemo_eval_mirror_20261125")
    ap.add_argument("--parallel-workers", type=int, default=8)
    ap.add_argument("--parallelize-dt", choices=["true", "false"], default="true")
    ap.add_argument("--dt-rtg-mode", default=None,
                    help="Optional override for candidate_dt.rtg_mode")
    ap.add_argument("--dt-rtg-value", type=float, default=None,
                    help="Optional override for candidate_dt.rtg_value")
    ap.add_argument("--dt-rtg-update-mode", default=None,
                    choices=["fixed", "reward_decay"],
                    help="Optional candidate_dt.rtg_update_mode override")
    args = ap.parse_args()

    base = json.loads(CANONICAL.read_text())
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = (
        Path(args.cache_root)
        if args.cache_root
        else out_dir.parent / "reference_cache"
    )
    if not (ROOT / args.data_cache).is_dir():
        raise SystemExit(f"data mirror not found: {args.data_cache}")

    common_heldout = dict(base["heldout"])
    common_heldout["action_mode"] = args.action_mode
    common_heldout["cache_dir"] = args.data_cache
    common_heldout["parallelize_candidate_dt"] = args.parallelize_dt == "true"
    common_heldout["parallel_workers"] = int(args.parallel_workers)

    dt_policy = None
    ppo_template = None
    for policy in base["policies"]:
        if policy.get("name") == "candidate_dt":
            dt_policy = dict(policy)
        elif policy.get("name") == "ppo_reference":
            ppo_template = dict(policy)
    if dt_policy is None or ppo_template is None:
        raise SystemExit("canonical config missing candidate_dt or ppo_reference")
    if args.dt_rtg_mode is not None:
        dt_policy["rtg_mode"] = args.dt_rtg_mode
    if args.dt_rtg_value is not None:
        dt_policy["rtg_value"] = float(args.dt_rtg_value)
    if args.dt_rtg_update_mode is not None:
        dt_policy["rtg_update_mode"] = args.dt_rtg_update_mode

    dt_cfg = {
        **base,
        "reference_cache_dir": str((cache_root / f"dt__{args.action_mode}").relative_to(ROOT)),
        "heldout": common_heldout,
        "policies": [dt_policy],
        "_provenance": {
            "derived_from": str(CANONICAL.relative_to(ROOT)),
            "generated_by": "scripts/post_arxiv_a_make_eval_configs.py",
            "action_mode": args.action_mode,
            "note": "scenarios/battery/physics copied verbatim from canonical expanded_full",
        },
    }
    dt_path = out_dir / f"expanded_{args.action_mode}__dt.json"
    dt_path.write_text(json.dumps(dt_cfg, indent=2) + "\n")

    for tag in SEEDS:
        ppo_policy = dict(ppo_template)
        ppo_policy["model_path"] = f"{PPO_DIR}/{tag}_4003k.zip"
        if args.action_mode != "full_fcas":
            ppo_policy["allow_action_space_truncation"] = True
            ppo_policy["action_space_truncation_note"] = (
                f"9-D full_fcas-trained PPO checkpoint evaluated in {args.action_mode} "
                "environment; only the leading env action dimensions are consumed."
            )
        ppo_cfg = {
            **base,
            "reference_cache_dir": str((cache_root / f"{tag}__{args.action_mode}").relative_to(ROOT)),
            "heldout": common_heldout,
            "policies": [ppo_policy],
            "_provenance": {
                "derived_from": str(CANONICAL.relative_to(ROOT)),
                "generated_by": "scripts/post_arxiv_a_make_eval_configs.py",
                "action_mode": args.action_mode,
                "ppo_model_path": ppo_policy["model_path"],
                "note": "scenarios/battery/physics copied verbatim from canonical expanded_full",
            },
        }
        path = out_dir / f"expanded_{args.action_mode}__{tag}.json"
        path.write_text(json.dumps(ppo_cfg, indent=2) + "\n")
        print(f"wrote {path.relative_to(ROOT)}")
    print(f"wrote {dt_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
