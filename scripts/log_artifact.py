#!/usr/bin/env python3
"""Record compact, machine-readable provenance for generated artifacts.

Captures SHA-256 hashes and sizes for artifacts, inputs (models/configs/data),
the current git commit/status, command strings, seeds, timestamps and Python
runtime metadata.  Paths inside the repository are stored relative to the repo
root; paths outside the repository are reduced to a basename plus an external
marker so public manifests do not leak private local directories.

Usage:
    python3 scripts/log_artifact.py \
        --output eval_output/post_arxiv_a_20261215/manifest.json \
        --artifact eval_output/post_arxiv_a_20261215/results.json \
        --input models/aemo/dt/aemo_dt_sdp_jtsoc_v2cal.pt \
        --config configs/aemo_autoresearch_evaluator.sdp_teacher_expanded_full.json \
        --seed 0 --seed 1 --seed 2 \
        --command "python3 scripts/autoresearch_evaluator.py ..." \
        --note "full_fcas expanded evaluation"
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]

MAX_EMBEDDED_CONFIG_BYTES = 50_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(path: Path) -> str:
    """Return a repo-relative path when possible, otherwise a sanitized name."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return f"<external>/{resolved.name}"


def file_record(path: Path, *, embed_config: bool = False) -> dict[str, Any]:
    resolved = path.resolve()
    rec: dict[str, Any] = {
        "path": safe_path(resolved),
        "exists": resolved.is_file(),
    }
    if not resolved.is_file():
        return rec
    stat = resolved.stat()
    rec.update(
        {
            "sha256": sha256_file(resolved),
            "size_bytes": int(stat.st_size),
            "mtime_utc": dt.datetime.fromtimestamp(
                stat.st_mtime, tz=dt.timezone.utc
            ).isoformat(timespec="seconds"),
        }
    )
    if embed_config and resolved.suffix.lower() == ".json":
        if stat.st_size <= MAX_EMBEDDED_CONFIG_BYTES:
            try:
                rec["content"] = json.loads(resolved.read_text(encoding="utf-8"))
            except Exception:
                rec["content_error"] = "invalid_json"
        else:
            rec["content_omitted"] = f"larger than {MAX_EMBEDDED_CONFIG_BYTES} bytes"
    return rec


def artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved.is_dir():
        files = []
        for child in sorted(p for p in resolved.rglob("*") if p.is_file()):
            files.append(
                {
                    "path": str(child.relative_to(resolved)),
                    "sha256": sha256_file(child),
                    "size_bytes": int(child.stat().st_size),
                }
            )
        return {
            "path": safe_path(resolved),
            "kind": "directory",
            "file_count": len(files),
            "total_size_bytes": int(sum(f["size_bytes"] for f in files)),
            "files": files,
        }
    return {"path": safe_path(resolved), "kind": "file", **file_record(resolved)}


def _run_git(args: list[str], *, strip: bool = True) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip() if strip else out.stdout.rstrip("\n")
    except Exception:
        return None


def git_info() -> dict[str, Any]:
    commit = _run_git(["rev-parse", "HEAD"])
    branch = _run_git(["branch", "--show-current"])
    # Porcelain status is fixed-width: two status columns + space + path.
    # Do not strip leading whitespace or the first line's path loses a char.
    status = _run_git(["status", "--porcelain"], strip=False)
    lines = [line for line in (status or "").splitlines() if line.strip()]
    return {
        "commit": commit,
        "branch": branch or None,
        "dirty": bool(lines),
        "changed_tracked_files": [
            line[3:].strip() for line in lines if not line.startswith("??")
        ],
        "untracked_files_count": sum(1 for line in lines if line.startswith("??")),
    }


def build_manifest(
    *,
    artifacts: Iterable[Path] = (),
    inputs: Iterable[Path] = (),
    configs: Iterable[Path] = (),
    commands: Iterable[str] = (),
    seeds: Iterable[int] = (),
    note: str | None = None,
    status: str = "success",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = dt.datetime.now(dt.timezone.utc)
    manifest: dict[str, Any] = {
        "schema": "energydecision.artifact_provenance.v1",
        "generated_at_utc": now.isoformat(timespec="seconds"),
        "status": status,
        "git": git_info(),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "seeds": sorted({int(s) for s in seeds}),
        "commands": [str(c) for c in commands],
        "configs": [file_record(Path(p), embed_config=True) for p in configs],
        "inputs": [file_record(Path(p)) for p in inputs],
        "artifacts": [artifact_record(Path(p)) for p in artifacts],
    }
    if note:
        manifest["note"] = note
    if extra:
        manifest["extra"] = extra
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write artifact provenance manifest JSON")
    ap.add_argument("--output", required=True, help="Manifest JSON path to write")
    ap.add_argument("--artifact", action="append", default=[])
    ap.add_argument("--input", action="append", default=[])
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--command", action="append", default=[])
    ap.add_argument("--seed", action="append", type=int, default=[])
    ap.add_argument("--note", default=None)
    ap.add_argument("--status", default="success")
    ap.add_argument(
        "--extra-json",
        default=None,
        help="Optional JSON object string merged into the manifest's extra field",
    )
    args = ap.parse_args(argv)
    extra = json.loads(args.extra_json) if args.extra_json else None
    manifest = build_manifest(
        artifacts=[Path(p) for p in args.artifact],
        inputs=[Path(p) for p in args.input],
        configs=[Path(p) for p in args.config],
        commands=args.command,
        seeds=args.seed,
        note=args.note,
        status=args.status,
        extra=extra,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
