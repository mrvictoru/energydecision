# Audit evidence index

This directory is the evidence trail for the preprint. It contains the current corrected-PPO baseline evidence, historical provenance records, dated findings and reproduction scripts.

Current release tag: `preprint-v2-baseline-corrected`.

## Current source of truth

| Path | Purpose |
|---|---|
| [ppo_retrain_20261125.md](ppo_retrain_20261125.md) | Full PPO retraining protocol, seed-level results and conclusions |
| [artifacts/ppo_retrain_seed_aggregate_20261125.json](artifacts/ppo_retrain_seed_aggregate_20261125.json) | Canonical three-seed aggregate used by the paper table (provenance P4/P5) |
| [artifacts/ppo_retrain_stats_20261125.json](artifacts/ppo_retrain_stats_20261125.json) | Per-seed identity-surface cells and statistics |
| [artifacts/ppo_retrain_impact_seeds_20261125.json](artifacts/ppo_retrain_impact_seeds_20261125.json) | Seed-specific impact results |
| [provenance.tsv](provenance.tsv) | Claim-by-claim map; rows P4/P5 are `CURRENT`, E3/C3–C5 are `SUPERSEDED` |
| [../../docs/reproduction.md](../../docs/reproduction.md) | Canonical reproduction guide and expected aggregate values |

Current corrected claims: DT/PPO within-cell seed-mean ratios **1.70× / 1.20× / 1.69× / 1.60×**; dispatch CI includes zero; impact seed-mean ratio **1.60×** with **8/9** wins; seed-specific impact ratios **0.91×–2.96×**.

## Post-submission evidence

Post-submission Priority-A evidence (2026-12-15) is kept separate from the frozen preprint claims and headline artifacts:

- [artifacts/post_arxiv_a_20261215/README.md](artifacts/post_arxiv_a_20261215/README.md) — full-FCAS/multi-market harmonisation check, impact-aware `j_t_soc` validation, near-zero fallback RTG sweep, fixed-vs-decay RTG comparison, Oracle_MI diagnosis, and provenance manifest.
- [artifacts/post_arxiv_a_20261215/results.json](artifacts/post_arxiv_a_20261215/results.json) and [manifest.json](artifacts/post_arxiv_a_20261215/manifest.json) — compact results and hashes.
- [artifacts/post_arxiv_b_20261216/README.md](artifacts/post_arxiv_b_20261216/README.md) — **Post-submission Priority-B evidence (2026-12-16), not headline claims:** extra tuned PPO seeds 3/4, 5-seed identity/impact results, hierarchical seed-variance model, and provenance manifest.
- [artifacts/post_arxiv_b_20261216/results.json](artifacts/post_arxiv_b_20261216/results.json) and [manifest.json](artifacts/post_arxiv_b_20261216/manifest.json) — compact results and hashes.

## Historical evidence

These files are retained for provenance and are not current headline claims:

- [audit_findings.md](audit_findings.md): 2026-09-21 dated audit; superseded in scope by the 2026-11-25 PPO retrain
- [small_n_assessment.md](small_n_assessment.md): historical small-sample expansion; old-PPO numbers are historical
- [artifacts/cache_data_staleness_finding.md](artifacts/cache_data_staleness_finding.md): stale-cache finding
- [artifacts/stagec_v2cal_extended_significance.json](artifacts/stagec_v2cal_extended_significance.json): old-PPO identity artifact (provenance E3)
- [artifacts/stagec_v2cal_impact_analysis.json](artifacts/stagec_v2cal_impact_analysis.json): old-PPO impact artifact (provenance C3–C5)
- `results.json.pre_v2cal_backup`, dated logs and shell scripts under this directory

## Scripts

- `scripts/ppo_retrain_*.py` at the repository root regenerate the current artifacts and compact audit records.
- [upload_hf_cards.py](upload_hf_cards.py) uploads the local Hugging Face cards.
- Dated shell scripts (`run_extended_surfaces.sh`, `run_v2cal_impact.sh`, etc.) assume original paths; use separate output directories when rerunning.

## Navigation

- Up: [paper directory](../README.md)
- Up: [preprint reproduction guide](../../docs/reproduction.md)
- Down: [artifact index](artifacts/README.md)
