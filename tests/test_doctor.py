"""Tests for the ``fedlora-doctor`` environment validation CLI."""

from __future__ import annotations

import json
import sys
from collections import namedtuple
from pathlib import Path

import pytest

from fedlora_music import doctor


def test_check_python_supported_and_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "version_info", (3, 12, 5, "final", 0))
    assert doctor.check_python().status == "ok"

    monkeypatch.setattr(sys, "version_info", (3, 13, 0, "final", 0))
    res = doctor.check_python()
    assert res.status == "fail"
    assert ">=3.11,<3.13" in res.detail


def test_check_packages_flags_missing_required_and_optional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        doctor, "_pkg_version", lambda name: None if name in {"peft", "toga"} else "1.0.0"
    )
    results = {r.name: r for r in doctor.check_packages()}
    assert results["package:peft"].status == "fail"
    assert results["package:torch"].status == "ok"
    assert results["package:toga"].status == "warn"
    assert results["package:toga"].required is False


def test_check_hardware_cpu_cuda_and_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx: "Fake RTX")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    res = doctor.check_hardware()
    assert res.status == "ok"
    assert "CUDA" in res.detail and "bf16" in res.detail

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert doctor.check_hardware().status == "ok"
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert doctor.check_hardware().status == "warn"


def test_check_tools_required_vs_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_which", lambda name: "/usr/bin/git" if name == "git" else None)
    results = {r.name: r for r in doctor.check_tools()}
    assert results["tool:git"].status == "ok"
    assert results["tool:flwr"].status == "fail"
    assert results["tool:uv"].status == "warn"
    assert results["tool:docker"].status == "warn"


def test_check_disk_warns_below_threshold(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    Usage = namedtuple("Usage", ["total", "used", "free"])
    monkeypatch.setattr(
        doctor.shutil, "disk_usage", lambda _p: Usage(10 * 1024**3, 9 * 1024**3, 512 * 1024**2)
    )
    res = doctor.check_disk(tmp_path / "nonexistent" / "child", min_gb=1.0)
    assert res.status == "warn"


def test_check_model_root_client_dir_and_node_config(tmp_path: Path) -> None:
    # model root: missing dir -> missing checkpoint -> ok
    assert doctor.check_model_root(tmp_path / "missing").status == "fail"
    root = tmp_path / "ACE-Step-1.5"
    root.mkdir()
    assert doctor.check_model_root(root).status == "fail"
    (root / "checkpoints" / "acestep-v15-turbo").mkdir(parents=True)
    assert doctor.check_model_root(root).status == "ok"

    # client dir: missing -> file -> writable dir
    assert doctor.check_client_dir(tmp_path / "new-client").status == "warn"
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x")
    assert doctor.check_client_dir(not_a_dir).status == "fail"
    client_dir = tmp_path / "client-0"
    client_dir.mkdir()
    assert doctor.check_client_dir(client_dir).status == "ok"

    # node config: missing -> malformed -> valid
    assert doctor.check_node_config(tmp_path / "missing.toml").status == "fail"
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("not = [valid toml", encoding="utf-8")
    assert doctor.check_node_config(bad_cfg).status == "fail"
    good_cfg = tmp_path / "node_config.toml"
    good_cfg.write_text(
        'allowed-backends = "toy"\nepsilon-budget = 10.0\nmin-noise-multiplier = 2.0\n',
        encoding="utf-8",
    )
    ok = doctor.check_node_config(good_cfg)
    assert ok.status == "ok"
    assert "allowed-backends=toy" in ok.detail


def test_main_json_and_text_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good_cfg = tmp_path / "node.toml"
    good_cfg.write_text('allowed-backends = "toy"\n', encoding="utf-8")
    client_dir = tmp_path / "client"
    client_dir.mkdir()

    rc = doctor.main(["--client-dir", str(client_dir), "--node-config", str(good_cfg), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    names = {c["name"] for c in payload["checks"]}
    assert {"python", "client-dir", "node-config", "hardware", "disk"} <= names

    # Failing check returns exit code 1
    rc_fail = doctor.main(["--model-root", str(tmp_path / "missing")])
    assert rc_fail == 1
    assert "Environment check: FAIL" in capsys.readouterr().out


def test_main_strict_fails_on_warnings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        doctor,
        "run_checks",
        lambda **_kw: [
            doctor.CheckResult("python", "ok", "3.12"),
            doctor.CheckResult("hardware", "warn", "CPU only", required=False),
        ],
    )
    assert doctor.main([]) == 0
    capsys.readouterr()
    assert doctor.main(["--strict"]) == 1
    assert "Environment check: WARN" in capsys.readouterr().out
