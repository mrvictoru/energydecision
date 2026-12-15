#!/usr/bin/env python3
"""Assemble the compact consolidated post-submission Priority-A results JSON."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: str):
    return json.loads((ROOT / path).read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval_output/post_arxiv_a_20261215")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    base = Path(args.root)
    out = ROOT / args.out if args.out else ROOT / base / "results.json"
    payload = {
        "schema": "energydecision.post_arxiv_a_results.v1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "scope": (
            "Post-submission Priority-A evidence only; no manuscript/PDF/audit headline "
            "file was modified."
        ),
        "components": {
            "expanded_full_fcas_existing_validation": str(
                base / "expanded_full_fcas_existing.json"
            ),
            "expanded_protocol_comparison": str(base / "expanded_compare.json"),
            "expanded_protocol_comparison_counterfactual_paired": str(
                base / "expanded_compare_counterfactual_paired.json"
            ),
            "multi_market_counterfactual_validation": str(
                base / "expanded_multi_market/reconstructed_from_full_fcas/reconstruction_report.json"
            ),
            "impact": str(base / "impact/impact_analysis.json"),
            "oracle_mi_diagnostics": str(base / "oracle_mi/oracle_mi_summary.json"),
        },
        "expanded_full_fcas_existing_validation": load(
            str(base / "expanded_full_fcas_existing.json")
        ),
        "expanded_protocol_comparison": load(str(base / "expanded_compare.json")),
        "expanded_protocol_comparison_counterfactual_paired": load(
            str(base / "expanded_compare_counterfactual_paired.json")
        ),
        "multi_market_counterfactual_validation": load(
            str(base / "expanded_multi_market/reconstructed_from_full_fcas/reconstruction_report.json")
        ),
        "impact": load(str(base / "impact/impact_analysis.json")),
        "oracle_mi_diagnostics": load(str(base / "oracle_mi/oracle_mi_summary.json")),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
