"""Tests for security helpers, checkpoint resume, recovery, memory cleanup, and transfer CLIs."""

from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import make_songs
from flwr.app import Context, RecordDict
from flwr.supercore.task_identity import TaskIdentity
from safetensors.torch import save_file

from fedlora_music import doctor, identity, model, prepare, security, server_app, transfer
from fedlora_music.store import ClientStore


def test_private_key_permission_checks(tmp_path: Path) -> None:
    missing = tmp_path / "missing_key"
    with pytest.raises(FileNotFoundError):
        security.check_private_key_permissions(missing)

    key = tmp_path / "supernode_key"
    key.write_text("secret", encoding="utf-8")
    if os.name == "posix":
        os.chmod(key, 0o600)
        security.check_private_key_permissions(key)

        os.chmod(key, 0o644)
        with pytest.raises(PermissionError, match="chmod 600"):
            security.check_private_key_permissions(key)

        # ensure_identity also rejects overly permissive existing key
        keys_dir = tmp_path / "id_keys"
        priv, _ = identity.ensure_identity(keys_dir)
        os.chmod(priv, 0o644)
        with pytest.raises(PermissionError, match="chmod 600"):
            identity.ensure_identity(keys_dir)

        # fedlora-doctor flags overly permissive key inside client-dir
        client_dir = tmp_path / "client"
        (client_dir / "keys").mkdir(parents=True)
        bad_key = client_dir / "keys" / "supernode_key"
        bad_key.write_text("k", encoding="utf-8")
        os.chmod(bad_key, 0o644)
        res = {r.name: r for r in doctor.run_checks(client_dir=client_dir)}
        assert res["identity-key"].status == "fail"
        os.chmod(bad_key, 0o600)
        res_ok = {r.name: r for r in doctor.run_checks(client_dir=client_dir)}
        assert res_ok["identity-key"].status == "ok"


def test_checksum_manifest_and_redaction(tmp_path: Path) -> None:
    d = tmp_path / "weights"
    d.mkdir()
    f = d / "adapter.safetensors"
    f.write_bytes(b"weights-bytes")

    manifest = security.write_checksum_manifest(d)
    assert manifest.is_file()
    verified = security.verify_checksum_manifest(d)
    assert "adapter.safetensors" in verified

    # Tampered file raises ValueError.
    f.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        security.verify_checksum_manifest(d)

    # Missing file raises FileNotFoundError.
    f.unlink()
    with pytest.raises(FileNotFoundError, match="missing file"):
        security.verify_checksum_manifest(d)

    # Redact PEM private key blocks.
    raw = (
        "prefix\n-----BEGIN OPENSSH PRIVATE KEY-----\nabc123\n"
        "-----END OPENSSH PRIVATE KEY-----\nsuffix"
    )
    redacted = security.redact_secrets(raw)
    assert "abc123" not in redacted and "[REDACTED PRIVATE KEY]" in redacted
    assert len(security.stable_digest(["a", "b"])) == 64


def test_safe_extract_tar_blocks_traversal_absolute_and_symlinks(tmp_path: Path) -> None:
    def make_tar(path: Path, members: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
        with tarfile.open(path, "w:gz") as tf:
            for info, data in members:
                if data is not None:
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
                else:
                    tf.addfile(info)
        return path

    # Path traversal blocked
    t1 = make_tar(tmp_path / "trav.tar.gz", [(tarfile.TarInfo("../evil.txt"), b"x")])
    with pytest.raises(ValueError, match="escapes destination"):
        security.safe_extract_tar(t1, tmp_path / "out1")

    # Absolute path blocked
    t2 = make_tar(tmp_path / "abs.tar.gz", [(tarfile.TarInfo("/etc/passwd"), b"x")])
    with pytest.raises(ValueError, match="absolute path"):
        security.safe_extract_tar(t2, tmp_path / "out2")

    # Symlink blocked
    sym = tarfile.TarInfo("link")
    sym.type = tarfile.SYMTYPE
    sym.linkname = "/etc/passwd"
    t3 = make_tar(tmp_path / "sym.tar.gz", [(sym, None)])
    with pytest.raises(ValueError, match="unsupported type"):
        security.safe_extract_tar(t3, tmp_path / "out3")


def test_store_recovery_and_model_memory_cleanup(tmp_path: Path) -> None:
    store = ClientStore(tmp_path / "client-0")
    store.record_source("train", tmp_path / "songs")
    (store.root / "sources.tmp").write_text("partial", encoding="utf-8")
    (store.root / "state").mkdir(parents=True, exist_ok=True)
    (store.root / "state" / "privacy_ledger.tmp").write_text("partial", encoding="utf-8")
    assert store.cleanup_stale_tmp() == 2

    local = store.model("toy/tiny")
    local.state_dir.mkdir(parents=True, exist_ok=True)
    (local.state_dir / "personal_adapter.tmp").write_bytes(b"partial")
    assert local.cleanup_stale_tmp() == 1
    assert local.last_completed_round() == 0

    local.log_path.write_text(
        '{"round": 1, "loss": 1.5}\n{"round": 2, "loss": 1.2}\n{corrupt partial line\n',
        encoding="utf-8",
    )
    assert local.last_completed_round() == 2

    model.release_accelerator_memory(torch.device("cpu"))
    model.clear_runtime_cache()


def test_server_checkpoint_resume_and_integrity_guards(
    monkeypatch: pytest.MonkeyPatch, run_config: dict[str, Any], tmp_path: Path
) -> None:
    from test_federation_e2e import _InProcessGrid

    for attr in ("_task_id", "_run_id", "_node_id"):
        monkeypatch.setattr(TaskIdentity, attr, 1)

    for i in range(2):
        songs = make_songs(tmp_path / f"s-{i}", n=2)
        assert (
            prepare.main(
                [
                    "--audio-dir",
                    str(songs),
                    "--client-dir",
                    str(tmp_path / "clients" / f"client-{i}"),
                    "--model-backend",
                    "toy",
                ]
            )
            == 0
        )

    rc = {
        **run_config,
        "num-server-rounds": 1,
        "min-train-nodes": 2,
        "min-available-nodes": 2,
        "dp-noise-multiplier": 4.0,
        "dp-epsilon-budget": 20.0,
    }
    grid1 = _InProcessGrid(rc, {10: {"partition-id": 0}, 20: {"partition-id": 1}})
    server_app.main(grid1, Context(1, 0, {}, RecordDict(), rc))

    state_file = tmp_path / "server_out" / server_app.SERVER_STATE_FILE
    meta1 = json.loads(state_file.read_text(encoding="utf-8"))
    assert meta1["rounds_completed"] == 1
    assert len(meta1["adapter_sha256"]) == 64

    # Resume for 1 more round -> rounds_completed increments to 2.
    rc_resume = {**rc, "resume": True}
    grid2 = _InProcessGrid(rc_resume, {10: {"partition-id": 0}, 20: {"partition-id": 1}})
    server_app.main(grid2, Context(2, 0, {}, RecordDict(), rc_resume))
    meta2 = json.loads(state_file.read_text(encoding="utf-8"))
    assert meta2["rounds_completed"] == 2

    # Fingerprint mismatch refuses resume.
    meta2["model_fingerprint"] = "different-fingerprint"
    state_file.write_text(json.dumps(meta2), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        server_app._load_resume_checkpoint(tmp_path / "server_out", meta1["model_fingerprint"])

    # Tampered adapter file refuses resume via SHA-256 check.
    meta2["model_fingerprint"] = meta1["model_fingerprint"]
    state_file.write_text(json.dumps(meta2), encoding="utf-8")
    (tmp_path / "server_out" / server_app.GLOBAL_ADAPTER_FILE).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        server_app._load_resume_checkpoint(tmp_path / "server_out", meta1["model_fingerprint"])


def test_adapter_export_import_privacy_guard_and_integrity(tmp_path: Path) -> None:
    server_out = tmp_path / "server_out"
    server_out.mkdir()
    save_file({"w": torch.ones(2, 2)}, str(server_out / "global_adapter.safetensors"))

    bundle = tmp_path / "global.tar.gz"
    assert (
        transfer.main_export(
            [
                "adapter",
                "--kind",
                "global",
                "--server-output-dir",
                str(server_out),
                "--model-backend",
                "toy",
                "--out",
                str(bundle),
            ]
        )
        == 0
    )
    assert bundle.is_file()

    # Import succeeds with matching backend and fails on mismatched backend unless --force.
    dest = tmp_path / "restored"
    assert (
        transfer.main_import(
            ["adapter", "--bundle", str(bundle), "--dest", str(dest), "--model-backend", "toy"]
        )
        == 0
    )
    assert (dest / "global_adapter.safetensors").is_file()
    assert (dest / "manifest.json").is_file()

    with pytest.raises(ValueError, match="expected 'acestep/acestep-v15-turbo'"):
        transfer.import_adapter(
            bundle=bundle, dest=tmp_path / "bad", expected_model_key="acestep/acestep-v15-turbo"
        )
    transfer.import_adapter(
        bundle=bundle,
        dest=tmp_path / "forced",
        expected_model_key="acestep/acestep-v15-turbo",
        force=True,
    )

    # Personal / fused adapters refuse export without --include-private.
    client_dir = tmp_path / "client-0"
    local = ClientStore(client_dir).model("toy/tiny")
    local.save_tensors(local.personal_adapter_path, {"p": torch.zeros(2, 2)})
    local.fused_adapter_dir.mkdir(parents=True)
    (local.fused_adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    save_file({"f": torch.ones(2, 2)}, str(local.fused_adapter_dir / "adapter_model.safetensors"))

    with pytest.raises(PermissionError, match="--include-private"):
        transfer.export_adapter(
            kind="personal",
            out_path=tmp_path / "p.tar.gz",
            client_dir=client_dir,
            model_key="toy/tiny",
        )
    with pytest.raises(PermissionError, match="--include-private"):
        transfer.export_adapter(
            kind="fused",
            out_path=tmp_path / "f.tar.gz",
            client_dir=client_dir,
            model_key="toy/tiny",
        )

    fused_bundle = transfer.export_adapter(
        kind="fused",
        out_path=tmp_path / "f.tar.gz",
        client_dir=client_dir,
        model_key="toy/tiny",
        include_private=True,
    )
    imported_meta = transfer.import_adapter(bundle=fused_bundle, dest=tmp_path / "fused_restored")
    assert imported_meta["contains_private_weights"] is True
    assert (tmp_path / "fused_restored" / "fused_adapter" / "adapter_config.json").is_file()


def test_experiment_export_import_excludes_audio_keys_and_weights(tmp_path: Path) -> None:
    exp_dir = tmp_path / "my-exp"
    (exp_dir / "plots").mkdir(parents=True)
    (exp_dir / "audio" / "train").mkdir(parents=True)
    (exp_dir / "keys").mkdir(parents=True)
    (exp_dir / "state").mkdir(parents=True)

    (exp_dir / "summary.json").write_text('{"schema_version": 1}', encoding="utf-8")
    (exp_dir / "report.md").write_text("# report\n", encoding="utf-8")
    (exp_dir / "plots" / "privacy_utility.svg").write_text("<svg/>", encoding="utf-8")
    # Sensitive / non-portable files that must NOT be exported.
    (exp_dir / "audio" / "train" / "private.wav").write_bytes(b"RIFF")
    (exp_dir / "keys" / "supernode_key").write_text("SECRET", encoding="utf-8")
    (exp_dir / "state" / "personal_adapter.safetensors").write_bytes(b"WEIGHTS")

    bundle = tmp_path / "exp.tar.gz"
    assert (
        transfer.main_export(["experiment", "--exp-dir", str(exp_dir), "--out", str(bundle)]) == 0
    )

    dest = tmp_path / "imported-exp"
    assert transfer.main_import(["experiment", "--bundle", str(bundle), "--dest", str(dest)]) == 0
    assert (dest / "summary.json").is_file()
    assert (dest / "report.md").is_file()
    assert (dest / "plots" / "privacy_utility.svg").is_file()
    assert not (dest / "audio").exists()
    assert not (dest / "keys").exists()
    assert not (dest / "state").exists()
