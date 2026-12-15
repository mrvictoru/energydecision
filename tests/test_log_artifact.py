"""Tests for scripts/log_artifact.py provenance manifests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import log_artifact


def test_file_record_hashes_file_and_embeds_small_json(tmp_path):
    cfg = tmp_path / "cfg.json"
    payload = {"action_mode": "full_fcas", "scenarios": 30}
    cfg.write_text(json.dumps(payload))
    rec = log_artifact.file_record(cfg, embed_config=True)
    assert rec["exists"] is True
    assert rec["sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert rec["size_bytes"] == cfg.stat().st_size
    assert rec["content"] == payload


def test_manifest_captures_git_commands_seeds_and_artifacts(tmp_path):
    artifact = tmp_path / "result.json"
    artifact.write_text('{"profit": 1.0}\n')
    manifest = log_artifact.build_manifest(
        artifacts=[artifact],
        inputs=[artifact],
        commands=["python3 demo.py --seed 0"],
        seeds=[1, 0, 1],
        note="unit test",
        extra={"surface": "expanded_full"},
    )
    assert manifest["schema"] == "energydecision.artifact_provenance.v1"
    assert manifest["seeds"] == [0, 1]
    assert manifest["commands"] == ["python3 demo.py --seed 0"]
    assert manifest["note"] == "unit test"
    assert manifest["extra"] == {"surface": "expanded_full"}
    assert "commit" in manifest["git"]
    assert manifest["artifacts"][0]["kind"] == "file"
    assert manifest["artifacts"][0]["sha256"] == hashlib.sha256(
        artifact.read_bytes()
    ).hexdigest()


def test_external_paths_are_sanitized():
    rec = log_artifact.file_record(Path("/tmp/not/a/repo/private_model.pt"))
    assert rec["path"] == "<external>/private_model.pt"
    assert "not/a/repo" not in rec["path"]


def test_git_info_preserves_leading_porcelain_path(monkeypatch):
    def fake_run_git(args, *, strip=True):
        if args == ["rev-parse", "HEAD"]:
            return "abc123"
        if args == ["branch", "--show-current"]:
            return "branch-name"
        if args == ["status", "--porcelain"]:
            return " M scripts/foo.py\n?? new.txt"
        return None

    monkeypatch.setattr(log_artifact, "_run_git", fake_run_git)
    info = log_artifact.git_info()
    assert info["changed_tracked_files"] == ["scripts/foo.py"]
    assert info["untracked_files_count"] == 1
    assert info["dirty"] is True


def test_cli_writes_manifest(tmp_path):
    artifact = tmp_path / "out.txt"
    artifact.write_text("ok")
    out = tmp_path / "manifest.json"
    rc = log_artifact.main(
        [
            "--output",
            str(out),
            "--artifact",
            str(artifact),
            "--command",
            "echo ok",
            "--seed",
            "2",
        ]
    )
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["schema"] == "energydecision.artifact_provenance.v1"
    assert data["seeds"] == [2]
    assert data["commands"] == ["echo ok"]
    assert data["artifacts"][0]["path"] == "<external>/out.txt"
