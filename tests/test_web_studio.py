"""Unit, API, and style-isolation security tests for the vendor-neutral local web studio."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load_file, save_file

from fedlora_music.config import LocalPolicy, PrivacySpec
from fedlora_music_web import cli, sharing
from fedlora_music_web.app import create_app
from fedlora_music_web.service import LocalStudioService


def _make_client(tmp_path: Path) -> tuple[LocalStudioService, TestClient]:
    svc = LocalStudioService(
        client_dir=tmp_path / "clients" / "client-0",
        server_output_dir=tmp_path / "server_out",
        app_dir=Path(__file__).resolve().parents[1],
        model_backend="toy",
    )
    return svc, TestClient(create_app(svc))


def test_audit_global_state_dict_enforces_style_isolation() -> None:
    good = {
        "decoder.0.q_proj.lora_A.global.weight": torch.ones(4, 8),
        "decoder.0.q_proj.lora_B.global.weight": torch.zeros(8, 4),
    }
    audit = sharing.audit_global_state_dict(good)
    assert audit["passed"] is True
    assert audit["contains_personal_weights"] is False
    assert audit["frozen_a_tensors"] == 1
    assert audit["trainable_b_tensors"] == 1

    with pytest.raises(sharing.StyleLeakageError, match="personal"):
        sharing.audit_global_state_dict(
            {**good, "decoder.0.q_proj.lora_B.personal.weight": torch.ones(8, 2)}
        )

    with pytest.raises(sharing.StyleLeakageError, match="non-global"):
        sharing.audit_global_state_dict({"decoder.0.q_proj.weight": torch.ones(8, 8)})

    with pytest.raises(ValueError, match="NaN"):
        sharing.audit_global_state_dict(
            {"decoder.0.q_proj.lora_B.global.weight": torch.tensor([float("nan")])}
        )


def test_end_to_end_studio_privacy_demo_round_and_ab_generation(tmp_path: Path) -> None:
    _, client = _make_client(tmp_path)

    # Serves studio HTML and static assets.
    assert client.get("/").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    # Cross-origin writes are blocked; loopback origin is allowed.
    blocked = client.post("/api/demo/round", headers={"Origin": "https://evil.example"})
    assert blocked.status_code == 403

    ov = client.get("/api/overview").json()
    assert ov["workspace"]["model_backend"] == "toy"
    assert ov["privacy"]["releases"] == 0

    # Update local policy -> persists node_config.toml.
    pol_res = client.put(
        "/api/policy",
        json={
            "epsilon_budget": 15.0,
            "min_noise_multiplier": 4.0,
            "max_dp_delta": 1e-5,
            "clip_norm": 0.05,
            "allowed_backends": ["toy", "acestep"],
        },
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert pol_res.status_code == 200
    assert pol_res.json()["config_exists"] is True

    # Ensure ECDSA P-384 SuperNode identity.
    id_res = client.post("/api/federation/identity")
    assert id_res.status_code == 200
    assert id_res.json()["public_key"].startswith("ecdsa-sha2-nistp384 ")

    # Run a local toy DP round.
    rnd = client.post("/api/demo/round")
    assert rnd.status_code == 200
    body = rnd.json()
    assert body["round"] == 1
    assert body["epsilon"] > 0
    assert body["overview"]["adapters"]["has_fused"] is True
    assert body["overview"]["adapters"]["has_personal"] is True

    # Generate A/B listening clips across all 4 variants and fetch playable audio.
    gen = client.post(
        "/api/studio/generate",
        json={
            "caption": "warm acoustic guitar, tape hiss",
            "duration": 0.3,
            "seed": 7,
            "variants": ["base", "global", "personal", "fused"],
            "adapter_scale": 1.0,
        },
    )
    assert gen.status_code == 200
    run = gen.json()
    assert [c["variant"] for c in run["clips"]] == ["base", "global", "personal", "fused"]
    for clip in run["clips"]:
        audio_resp = client.get(clip["audio_url"])
        assert audio_resp.status_code == 200
        assert audio_resp.content[:4] == b"RIFF"

    runs = client.get("/api/studio/runs").json()["runs"]
    assert len(runs) == 1 and runs[0]["run_id"] == run["run_id"]
    assert client.get("/api/federation/logs").status_code == 200


def test_safe_weight_sharing_blocks_personal_enforces_budget_and_merges_peers(
    tmp_path: Path,
) -> None:
    svc, client = _make_client(tmp_path)
    assert client.post("/api/demo/round").status_code == 200

    # Hard lockout: personal & fused exports are strictly 403 at API layer.
    for private_kind in ("personal", "fused"):
        resp = client.post(
            "/api/share/export",
            json={"source": "client_dp", "adapter_kind": private_kind, "sigma": 4.0},
        )
        assert resp.status_code == 403
        assert "blocked" in resp.json()["detail"].lower()

    # Client policy floor (min-noise-multiplier=5.0) overrides looser requested sigma=1.0!
    assert (
        client.put(
            "/api/policy",
            json={
                "epsilon_budget": 10.0,
                "min_noise_multiplier": 5.0,
                "max_dp_delta": 1e-5,
                "clip_norm": 0.05,
                "allowed_backends": ["toy"],
            },
        ).status_code
        == 200
    )
    prev = client.post("/api/share/preview", json={"source": "client_dp", "sigma": 1.0}).json()
    assert prev["allowed"] is True
    assert prev["effective_privacy"]["noise_multiplier"] == 5.0
    assert prev["ledger"]["epsilon_after"] > prev["ledger"]["epsilon_before"]

    # Export two DP-sanitized global bundles (simulating two peers sharing global weights).
    exp1 = client.post("/api/share/export", json={"source": "client_dp", "sigma": 5.0})
    assert exp1.status_code == 200
    m1 = exp1.json()["manifest"]
    assert m1["contains_private_weights"] is False
    assert m1["style_leakage_audit"]["contains_personal_weights"] is False
    assert m1["privacy_receipt"]["noise_multiplier"] == 5.0

    dl1 = client.get(exp1.json()["download_url"])
    assert dl1.status_code == 200
    b1_bytes = dl1.content

    exp2 = client.post("/api/share/export", json={"source": "client_dp", "sigma": 5.0})
    assert exp2.status_code == 200
    b2_bytes = client.get(exp2.json()["download_url"]).content

    # Verify single uploaded bundle.
    ver = client.post(
        "/api/share/verify",
        files={"bundle": ("peer1.tar.gz", b1_bytes, "application/gzip")},
    )
    assert ver.status_code == 200
    assert ver.json()["verified"] is True
    assert ver.json()["compatible"] is True

    # Merge both peer bundles via uniform FedAvg & re-fuse with unchanged personal adapter.
    personal_before = load_file(str(svc.local_store().personal_adapter_path))
    merge = client.post(
        "/api/share/merge",
        files=[
            ("bundles", ("peer1.tar.gz", b1_bytes, "application/gzip")),
            ("bundles", ("peer2.tar.gz", b2_bytes, "application/gzip")),
        ],
        data={"install_to_client": "true"},
    )
    assert merge.status_code == 200
    mres = merge.json()
    assert mres["peer_count"] == 2
    assert mres["aggregation"] == "uniform_fedavg_ffa_lora"
    assert mres["re_fused_with_personal"] is True

    # Personal style adapter on disk must remain bit-for-bit untouched by peer merge.
    personal_after = load_file(str(svc.local_store().personal_adapter_path))
    for k in personal_before:
        assert torch.equal(personal_before[k], personal_after[k])

    # Exhausting budget refuses client_dp exports (403); server share still succeeds (0 eps).
    assert (
        client.put(
            "/api/policy",
            json={
                "epsilon_budget": 0.1,
                "min_noise_multiplier": 5.0,
                "max_dp_delta": 1e-5,
                "clip_norm": 0.05,
                "allowed_backends": ["toy"],
            },
        ).status_code
        == 200
    )
    refused = client.post("/api/share/export", json={"source": "client_dp", "sigma": 5.0})
    assert refused.status_code == 403
    srv_exp = client.post("/api/share/export", json={"source": "server"})
    assert srv_exp.status_code == 200
    assert srv_exp.json()["manifest"]["privacy_receipt"]["additional_epsilon_spent"] == 0.0


def test_merge_rejects_mismatched_frozen_a_and_tampered_bundles(tmp_path: Path) -> None:
    def make_bundle(path: Path, state: dict[str, torch.Tensor], *, private: bool = False) -> Path:
        st_path = tmp_path / f"{path.stem}.safetensors"
        save_file(state, str(st_path))
        from fedlora_music.reproducibility import file_sha256

        manifest = {
            "schema_version": 1,
            "bundle_type": sharing.SAFE_BUNDLE_TYPE,
            "adapter_kind": "global",
            "contains_private_weights": private,
            "model_key": "toy/tiny",
            "model_fingerprint": "fp-1",
            "files": {"payload/global_adapter.safetensors": file_sha256(st_path)},
        }
        with tarfile.open(path, "w:gz") as tf:
            mb = json.dumps(manifest).encode("utf-8")
            info = tarfile.TarInfo("manifest.json")
            info.size = len(mb)
            tf.addfile(info, io.BytesIO(mb))
            tf.add(st_path, arcname="payload/global_adapter.safetensors")
        return path

    b_a = make_bundle(
        tmp_path / "a.tar.gz",
        {
            "decoder.0.q_proj.lora_A.global.weight": torch.ones(2, 4),
            "decoder.0.q_proj.lora_B.global.weight": torch.full((4, 2), 2.0),
        },
    )
    b_b = make_bundle(
        tmp_path / "b.tar.gz",
        {
            "decoder.0.q_proj.lora_A.global.weight": torch.zeros(2, 4),  # different shared A!
            "decoder.0.q_proj.lora_B.global.weight": torch.full((4, 2), 4.0),
        },
    )
    with pytest.raises(ValueError, match="shared frozen lora_A"):
        sharing.merge_global_bundles(
            bundle_paths=[b_a, b_b], out_adapter_path=tmp_path / "merged.safetensors"
        )

    b_priv = make_bundle(
        tmp_path / "priv.tar.gz",
        {"decoder.0.q_proj.lora_B.global.weight": torch.ones(4, 2)},
        private=True,
    )
    with pytest.raises(sharing.StyleLeakageError, match="contains_private_weights"):
        sharing.verify_global_bundle(bundle_path=b_priv)


def test_workspace_switch_cli_defaults_and_path_safety(tmp_path: Path) -> None:
    _, client = _make_client(tmp_path)

    # Path traversal rejected on download and audio endpoints.
    assert client.get("/api/share/download/..%2Fsecret").status_code in {400, 404}
    assert client.get("/api/studio/audio/..%2Fbad/base/x.wav").status_code in {400, 404}

    # Unknown backend rejected cleanly.
    bad_ws = client.put("/api/workspace", json={"model_backend": "nonexistent"})
    assert bad_ws.status_code == 400

    # CLI defaults bind strictly to 127.0.0.1.
    args = cli.build_parser().parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 8765

    # Preview handles missing local global adapter cleanly.
    prev = sharing.preview_dp_share(
        client_dir=tmp_path / "empty_client",
        model_key="toy/tiny",
        source="client_dp",
        privacy=PrivacySpec(0.05, 4.0, 1e-5, 20.0),
        policy=LocalPolicy(),
    )
    assert prev["allowed"] is False
    assert "No trained global adapter" in (prev["reason"] or "")
