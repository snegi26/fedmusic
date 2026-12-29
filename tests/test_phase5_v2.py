"""Tests for Phase 5 / v2: ECDSA bundle signing, trusted peers, robust aggregation,
style-leakage copy gate, multi-style personal profiles, blend scales, and Library & Prep.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict

from fedlora_music import identity as identity_mod
from fedlora_music.adapters import GLOBAL, PERSONAL, export_fused_adapter, fuse_adapters
from fedlora_music.aggregation import aggregate_state_dicts, validate_aggregation_config
from fedlora_music.config import AdapterSpec, FedLoRAConfig
from fedlora_music.server_app import RobustFedAvg
from fedlora_music_web.app import create_app
from fedlora_music_web.service import LocalStudioService


def _make_client(tmp_path: Path, name: str = "client-0") -> tuple[LocalStudioService, TestClient]:
    svc = LocalStudioService(
        client_dir=tmp_path / name,
        server_output_dir=tmp_path / f"server_{name}",
        app_dir=Path.cwd(),
        model_backend="toy",
    )
    return svc, TestClient(create_app(svc))


# -- 1. Byzantine-robust aggregation & RobustFedAvg --------------------------


def test_robust_aggregation_neutralizes_byzantine_outlier() -> None:
    shared_a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    s1 = {
        "decoder.q_proj.lora_A.global.weight": shared_a,
        "decoder.q_proj.lora_B.global.weight": torch.full((2, 2), 1.0),
    }
    s2 = {
        "decoder.q_proj.lora_A.global.weight": shared_a,
        "decoder.q_proj.lora_B.global.weight": torch.full((2, 2), 2.0),
    }
    s3 = {
        "decoder.q_proj.lora_A.global.weight": shared_a,
        "decoder.q_proj.lora_B.global.weight": torch.full((2, 2), 3.0),
    }
    s4 = {
        "decoder.q_proj.lora_A.global.weight": shared_a,
        "decoder.q_proj.lora_B.global.weight": torch.full((2, 2), 4.0),
    }
    poison = {
        "decoder.q_proj.lora_A.global.weight": shared_a,
        "decoder.q_proj.lora_B.global.weight": torch.full((2, 2), 1e5),
    }

    med = aggregate_state_dicts([s1, s2, s3, s4, poison], method="median")
    assert torch.allclose(med["decoder.q_proj.lora_A.global.weight"], shared_a)
    assert torch.allclose(med["decoder.q_proj.lora_B.global.weight"], torch.full((2, 2), 3.0))

    trimmed = aggregate_state_dicts([s1, s2, s3, s4, poison], method="trimmed_mean", trim_ratio=0.2)
    # Drops 1 lowest (1.0) and 1 highest (1e5), leaving mean(2, 3, 4) = 3.0.
    assert torch.allclose(trimmed["decoder.q_proj.lora_B.global.weight"], torch.full((2, 2), 3.0))

    with pytest.raises(ValueError, match="unknown aggregation method"):
        validate_aggregation_config("bogus")
    with pytest.raises(ValueError, match="trim_ratio"):
        validate_aggregation_config("trimmed_mean", 0.5)


def test_robust_fedavg_strategy_and_config() -> None:
    from flwr.supercore.task_identity import TaskIdentity

    shared_a = torch.ones((2, 2))
    prev_tid = getattr(TaskIdentity, "_task_id", None)
    prev_rid = getattr(TaskIdentity, "_run_id", None)
    prev_nid = getattr(TaskIdentity, "_node_id", None)
    TaskIdentity._task_id = 1
    TaskIdentity._run_id = 1
    TaskIdentity._node_id = 1
    try:
        replies = []
        for val in (1.0, 2.0, 500.0):
            sd = {
                "decoder.q_proj.lora_A.global.weight": shared_a,
                "decoder.q_proj.lora_B.global.weight": torch.full((2, 2), val),
            }
            msg = Message(
                content=RecordDict(
                    {
                        "arrays": ArrayRecord(torch_state_dict=sd),
                        "metrics": MetricRecord({"dp_weight": 1.0}),
                    }
                ),
                dst_node_id=0,
                message_type="train",
            )
            replies.append(msg)

        strat = RobustFedAvg(aggregation_method="median", weighted_by_key="dp_weight")
        arrays, metrics = strat.aggregate_train(server_round=1, replies=replies)
        assert arrays is not None
        assert metrics is not None
        agg_sd = arrays.to_torch_state_dict()
        assert torch.allclose(
            agg_sd["decoder.q_proj.lora_B.global.weight"], torch.full((2, 2), 2.0)
        )
    finally:
        TaskIdentity._task_id = prev_tid
        TaskIdentity._run_id = prev_rid
        TaskIdentity._node_id = prev_nid

    # FedLoRAConfig validates aggregation-method
    rc = {
        "model-backend": "toy",
        "clients-root": "./clients",
        "server-output-dir": "./out",
        "num-server-rounds": 1,
        "fraction-train": 1.0,
        "min-train-nodes": 1,
        "min-available-nodes": 1,
        "seed": 1,
        "target-modules": "q_proj",
        "global-rank": 4,
        "global-alpha": 4,
        "personal-rank": 2,
        "personal-alpha": 2,
        "lora-dropout": 0.0,
        "freeze-global-a": True,
        "local-steps": 1,
        "batch-size": 1,
        "lr-global": 1e-3,
        "lr-personal": 1e-3,
        "grad-clip": 1.0,
        "cfg-ratio": 0.0,
        "dp-clip-norm": 0.1,
        "dp-noise-multiplier": 4.0,
        "dp-delta": 1e-5,
        "dp-epsilon-budget": 20.0,
        "aggregation-method": "trimmed_mean",
        "aggregation-trim-ratio": 0.2,
    }
    cfg = FedLoRAConfig.from_run_config(rc)
    assert cfg.aggregation_method == "trimmed_mean"
    with pytest.raises(ValueError, match="unknown aggregation method"):
        FedLoRAConfig.from_run_config({**rc, "aggregation-method": "bad"})


# -- 2. ECDSA P-384 signing, tamper detection, trusted peers & copy gate -----


def test_signed_bundles_tamper_detection_trusted_peers_and_copy_gate(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path, "alice")
    assert client.post("/api/demo/round").status_code == 200

    # Export a signed DP global bundle (default sign=True)
    exp = client.post(
        "/api/share/export", json={"source": "client_dp", "sigma": 4.0, "clip_norm": 0.05}
    )
    assert exp.status_code == 200
    exp_body = exp.json()
    sig = exp_body["manifest"]["signature"]
    assert sig["signed"] is True
    assert sig["key_fingerprint"].startswith("SHA256:")
    signed_bytes = client.get(exp_body["download_url"]).content

    # Export an unsigned bundle as well
    exp_u = client.post(
        "/api/share/export",
        json={"source": "client_dp", "sigma": 4.0, "clip_norm": 0.05, "sign": False},
    )
    assert exp_u.status_code == 200
    assert exp_u.json()["manifest"]["signature"]["signed"] is False
    unsigned_bytes = client.get(exp_u.json()["download_url"]).content

    # Unsigned bundle rejected when require_signed=true
    r_unsig = client.post(
        "/api/share/verify",
        files={"bundle": ("unsigned.tar.gz", unsigned_bytes, "application/gzip")},
        data={"require_signed": "true"},
    )
    assert r_unsig.status_code == 403

    # Signed bundle rejected when require_trusted=true before peer is added
    r_untrusted = client.post(
        "/api/share/verify",
        files={"bundle": ("signed.tar.gz", signed_bytes, "application/gzip")},
        data={"require_trusted": "true"},
    )
    assert r_untrusted.status_code == 403

    # Register Alice's key in Trusted Peers
    id_res = client.post("/api/federation/identity").json()
    add_peer = client.post(
        "/api/peers", json={"name": "Alice Studio", "public_key": id_res["public_key"]}
    )
    assert add_peer.status_code == 200
    fp = add_peer.json()["key_fingerprint"]
    assert fp == sig["key_fingerprint"]

    # Now require_trusted=true passes and reports trusted=True + peer_name
    r_trusted = client.post(
        "/api/share/verify",
        files={"bundle": ("signed.tar.gz", signed_bytes, "application/gzip")},
        data={"require_signed": "true", "require_trusted": "true"},
    )
    assert r_trusted.status_code == 200
    v_sig = r_trusted.json()["signature"]
    assert v_sig["valid"] is True
    assert v_sig["trusted"] is True
    assert v_sig["peer_name"] == "Alice Studio"

    # Tampering with manifest.json inside the bundle must trigger 403 SignatureTrustError
    tampered_buf = io.BytesIO()
    with (
        tarfile.open(fileobj=io.BytesIO(signed_bytes), mode="r:gz") as zin,
        tarfile.open(fileobj=tampered_buf, mode="w:gz") as zout,
    ):
        for member in zin.getmembers():
            fobj = zin.extractfile(member)
            assert fobj is not None
            raw = fobj.read()
            if member.name == "manifest.json":
                m = json.loads(raw.decode("utf-8"))
                m["package_version"] = "9.9.9-tampered"
                raw = json.dumps(m, indent=2).encode("utf-8")
                member.size = len(raw)
            zout.addfile(member, io.BytesIO(raw))

    r_tamper = client.post(
        "/api/share/verify",
        files={"bundle": ("tampered.tar.gz", tampered_buf.getvalue(), "application/gzip")},
    )
    assert r_tamper.status_code == 403
    assert "tampered" in r_tamper.json()["detail"].lower()

    # Robust merge with median + require_trusted succeeds
    r_merge = client.post(
        "/api/share/merge",
        files=[
            ("bundles", ("b1.tar.gz", signed_bytes, "application/gzip")),
            ("bundles", ("b2.tar.gz", signed_bytes, "application/gzip")),
        ],
        data={"method": "median", "require_signed": "true", "require_trusted": "true"},
    )
    assert r_merge.status_code == 200
    assert r_merge.json()["aggregation_method"] == "median"

    # Remove trusted peer
    r_del = client.delete(f"/api/peers/{fp}")
    assert r_del.status_code == 200
    assert r_del.json()["peers"] == []

    # Pre-export CLAP style-leakage copy gate
    eval_run = svc.local_store().eval_dir / "runs" / "20261229-000000"
    eval_run.mkdir(parents=True, exist_ok=True)
    (eval_run / "report.json").write_text(
        json.dumps({"variants": {"global": {"copy": {"max_similarity": 0.94, "flagged": 1}}}}),
        encoding="utf-8",
    )
    prev_blocked = client.post(
        "/api/share/preview", json={"source": "client_dp", "max_copy_similarity": 0.90}
    ).json()
    assert prev_blocked["allowed"] is False
    assert prev_blocked["copy_gate_blocked"] is True

    exp_blocked = client.post(
        "/api/share/export", json={"source": "client_dp", "max_copy_similarity": 0.90}
    )
    assert exp_blocked.status_code == 403
    assert "copy gate" in exp_blocked.json()["detail"].lower()

    # Identity sign/verify unit sanity
    priv, _pub = identity_mod.ensure_identity(tmp_path / "keys_test")
    sig_blk = identity_mod.sign_payload(priv, b"hello-fedlora")
    assert identity_mod.verify_payload(b"hello-fedlora", sig_blk)["valid"] is True
    with pytest.raises(ValueError, match="invalid ECDSA signature"):
        identity_mod.verify_payload(b"tampered", sig_blk)


# -- 3. Multi-style personal profiles & independent blend scales -------------


def test_blend_scales_and_personal_profiles(tmp_path: Path) -> None:
    spec = AdapterSpec(
        target_modules=("q_proj",),
        global_rank=2,
        global_alpha=2,
        personal_rank=2,
        personal_alpha=2,
        lora_dropout=0.0,
        freeze_global_a=True,
    )
    g = {
        f"decoder.q_proj.lora_A.{GLOBAL}.weight": torch.ones((2, 3)),
        f"decoder.q_proj.lora_B.{GLOBAL}.weight": torch.full((4, 2), 2.0),
    }
    p = {
        f"decoder.q_proj.lora_A.{PERSONAL}.weight": torch.ones((2, 3)),
        f"decoder.q_proj.lora_B.{PERSONAL}.weight": torch.full((4, 2), 5.0),
    }
    fused = fuse_adapters(g, p, spec, global_scale=0.5, personal_scale=2.0)
    b = fused["q_proj.lora_B.weight"]
    assert torch.allclose(b[:, :2], torch.full((4, 2), 1.0))  # 0.5 * 2.0
    assert torch.allclose(b[:, 2:], torch.full((4, 2), 10.0))  # 2.0 * 5.0

    out_dir = export_fused_adapter(
        g, p, spec, tmp_path / "fused_out", global_scale=0.5, personal_scale=2.0
    )
    meta = json.loads((out_dir / "fedlora_meta.json").read_text(encoding="utf-8"))
    assert meta["global_scale"] == 0.5
    assert meta["personal_scale"] == 2.0

    with pytest.raises(ValueError, match="global_scale"):
        fuse_adapters(g, p, spec, global_scale=-0.1)

    # API multi-style profile workflow + blended A/B generation
    _svc, client = _make_client(tmp_path, "bob")
    assert client.post("/api/demo/round").status_code == 200

    r_save = client.post("/api/profiles", json={"name": "ambient-synth"})
    assert r_save.status_code == 200
    names = [pr["name"] for pr in r_save.json()["profiles"]]
    assert "ambient-synth" in names

    r_act = client.post("/api/profiles/activate", json={"name": "ambient-synth"})
    assert r_act.status_code == 200
    assert r_act.json()["active"] == "ambient-synth"

    # Cannot delete active profile
    assert client.delete("/api/profiles/ambient-synth").status_code == 400
    # Switch back to default, then delete ambient-synth
    assert client.post("/api/profiles/activate", json={"name": "default"}).status_code == 200
    assert client.delete("/api/profiles/ambient-synth").status_code == 200
    assert client.delete("/api/profiles/default").status_code == 400

    # Blended A/B generation records global_scale and personal_scale
    gen = client.post(
        "/api/studio/generate",
        json={
            "caption": "dreamy ambient synth pad",
            "duration": 0.4,
            "variants": ["base", "fused"],
            "global_scale": 0.4,
            "personal_scale": 1.6,
        },
    )
    assert gen.status_code == 200
    gbody = gen.json()
    assert gbody["global_scale"] == 0.4
    assert gbody["personal_scale"] == 1.6
    assert gbody["personal_profile"] == "default"
    assert len(gbody["clips"]) == 2


# -- 4. Zero-CLI Library & Prep workflow -------------------------------------


def test_zero_cli_library_upload_edit_prepare_and_delete(tmp_path: Path) -> None:
    _svc, client = _make_client(tmp_path, "carol")

    # Unsupported extension blocked
    bad = client.post(
        "/api/library/upload",
        files=[("tracks", ("evil.exe", b"mz", "application/octet-stream"))],
        data={"split": "train"},
    )
    assert bad.status_code == 400

    # Upload 2 train tracks and 1 eval track
    up_train = client.post(
        "/api/library/upload",
        files=[
            ("tracks", ("folk_01.wav", b"toy-audio-payload-1", "audio/wav")),
            ("tracks", ("folk_02.wav", b"toy-audio-payload-2", "audio/wav")),
        ],
        data={"split": "train", "caption": "acoustic guitar folk", "lyrics": "[Instrumental]"},
    )
    assert up_train.status_code == 200
    assert len(up_train.json()["added"]) == 2

    up_eval = client.post(
        "/api/library/upload",
        files=[("tracks", ("heldout_01.wav", b"toy-eval-payload", "audio/wav"))],
        data={"split": "eval", "caption": "heldout folk"},
    )
    assert up_eval.status_code == 200

    # Update caption metadata
    upd = client.put(
        "/api/library/track",
        json={
            "split": "train",
            "filename": "folk_01.wav",
            "caption": "fingerpicked acoustic folk",
            "lyrics": "[Verse 1] Soft rain",
        },
    )
    assert upd.status_code == 200
    train_tracks = upd.json()["splits"]["train"]["tracks"]
    assert any(t["caption"] == "fingerpicked acoustic folk" for t in train_tracks)

    # Prepare train & eval tensors directly via API (zero CLI)
    prep_tr = client.post("/api/library/prepare", json={"split": "train", "max_duration": 60.0})
    assert prep_tr.status_code == 200
    assert prep_tr.json()["processed"] == 2
    assert prep_tr.json()["library"]["splits"]["train"]["prepared_tensors"] == 2

    prep_ev = client.post("/api/library/prepare", json={"split": "eval", "max_duration": 60.0})
    assert prep_ev.status_code == 200
    assert prep_ev.json()["processed"] == 1
    assert prep_ev.json()["library"]["splits"]["eval"]["prepared_tensors"] == 1

    # Delete a track cleanly
    rem = client.delete("/api/library/track/train/folk_02.wav")
    assert rem.status_code == 200
    assert rem.json()["splits"]["train"]["track_count"] == 1
