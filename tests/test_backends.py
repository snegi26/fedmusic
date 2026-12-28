"""Model backend compatibility, contract, fingerprint, and import-isolation tests."""

from __future__ import annotations

import importlib.metadata
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import make_songs
from torch import nn

from fedlora_music.backends import (
    ENTRY_POINT_GROUP,
    ModelBackend,
    backend_class,
    backend_names,
    get_backend,
)
from fedlora_music.backends import base as backends_base
from fedlora_music.backends.acestep import AceStepBackend
from fedlora_music.backends.toy import ToyBackend
from fedlora_music.config import AdapterSpec, BackendNotAllowedError, LocalPolicy, ModelSpec
from fedlora_music.model import Runtime, load_base_with_adapters


def test_registry_lists_builtins_and_rejects_unknown_or_invalid_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert {"acestep", "toy"} <= set(backend_names())
    with pytest.raises(KeyError, match="unknown model backend"):
        backend_class("does-not-exist")

    # Entry point pointing to a non-ModelBackend object raises TypeError;
    # entry point attempting to shadow a built-in name is ignored.
    fake_mod = types.ModuleType("_fake_plugin_mod")
    fake_mod.NotABackend = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_fake_plugin_mod", fake_mod)

    ep_bad = importlib.metadata.EntryPoint(
        name="badplugin", value="_fake_plugin_mod:NotABackend", group=ENTRY_POINT_GROUP
    )
    ep_shadow = importlib.metadata.EntryPoint(
        name="toy", value="_fake_plugin_mod:NotABackend", group=ENTRY_POINT_GROUP
    )
    monkeypatch.setattr(
        "fedlora_music.backends.entry_points",
        lambda *, group: [ep_bad, ep_shadow] if group == ENTRY_POINT_GROUP else [],
    )

    assert backend_class("toy") is ToyBackend
    assert "badplugin" in backend_names()
    with pytest.raises(TypeError, match="ModelBackend"):
        backend_class("badplugin")


def test_backend_import_isolation_and_allowlist_runs_before_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Loading AceStepBackend class must not import the external `acestep` package.
    monkeypatch.delitem(sys.modules, "acestep", raising=False)
    cls = backend_class("acestep")
    assert cls is AceStepBackend
    assert "acestep" not in sys.modules

    # Disallowed plugin backend is rejected by LocalPolicy before backend_class runs.
    called = False

    def boom(_name: str) -> type[ModelBackend]:
        nonlocal called
        called = True
        raise AssertionError("backend_class should not be called for disallowed backends")

    monkeypatch.setattr("fedlora_music.backends.backend_class", boom)
    policy = LocalPolicy.from_node_config({"allowed-backends": "toy"})
    with pytest.raises(BackendNotAllowedError):
        policy.effective_model(ModelSpec(backend="untrusted_plugin", root=None, variant=""))
    assert not called


def test_fingerprint_files_stability_caching_and_invalidation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_file = tmp_path / "cache" / "fingerprints.json"
    monkeypatch.setattr(backends_base, "_FINGERPRINT_CACHE", cache_file)

    root = tmp_path / "weights"
    root.mkdir()
    w1 = root / "model.safetensors"
    w2 = root / "config.json"
    w1.write_bytes(b"weights-v1")
    w2.write_text('{"dim": 16}', encoding="utf-8")

    fp1 = backends_base.fingerprint_files(root, [w1, w2], extra="acestep:v1")
    assert cache_file.is_file()
    # Second call hits cache and produces identical digest.
    fp2 = backends_base.fingerprint_files(root, [w2, w1], extra="acestep:v1")
    assert fp1 == fp2 and len(fp1) == 64

    # Different extra tag changes fingerprint.
    assert backends_base.fingerprint_files(root, [w1, w2], extra="acestep:v2") != fp1

    # Mutating file bytes changes size/mtime and invalidates cache.
    w1.write_bytes(b"weights-v2-modified")
    fp3 = backends_base.fingerprint_files(root, [w1, w2], extra="acestep:v1")
    assert fp3 != fp1

    # Unwritable cache path does not break fingerprinting.
    bad_cache = tmp_path / "file_as_dir"
    bad_cache.write_text("block", encoding="utf-8")
    monkeypatch.setattr(backends_base, "_FINGERPRINT_CACHE", bad_cache / "fingerprints.json")
    assert backends_base.fingerprint_files(root, [w1, w2], extra="acestep:v1") == fp3


def test_toy_backend_contract_and_error_paths(tmp_path: Path) -> None:
    spec_a = ModelSpec(backend="toy", root=None, variant="")
    spec_b = ModelSpec(backend="toy", root=None, variant="alt")
    b_a = get_backend(spec_a)
    b_b = get_backend(spec_b)

    assert b_a.key == "toy/tiny"
    assert b_b.key == "toy/alt"
    assert b_a.fingerprint() != b_b.fingerprint()
    assert b_a.precision(torch.device("cpu")) == "fp32"

    # Loaded base model has frozen weights and exposes adapter_root.
    model = b_a.load_model(torch.device("cpu"), "fp32")
    assert hasattr(model, b_a.adapter_root)
    assert all(not p.requires_grad for p in model.parameters())

    # Actionable errors on missing tensors / missing source.
    with pytest.raises(FileNotFoundError, match="fedlora-prepare"):
        b_a.build_loader(tmp_path / "empty_tensors", batch_size=1)
    with pytest.raises(ValueError, match="audio folder or a dataset JSON"):
        b_a.prepare(audio_dir=None, dataset_json=None, out_dir=tmp_path / "out", max_duration=10.0)

    # Generator handles base, adapted with custom scale, and negative seed.
    songs = make_songs(tmp_path / "songs", n=2)
    res = b_a.prepare(audio_dir=songs, dataset_json=None, out_dir=tmp_path / "t", max_duration=5.0)
    assert res.processed == 2 and res.total == 2

    adapters = AdapterSpec(("q_proj", "k_proj", "v_proj", "o_proj"), 4, 4, 2, 2, 0.0, True)
    adapted_spec = ModelSpec(backend="toy", root=None, variant="", adapters=adapters)
    peft_model = load_base_with_adapters(adapted_spec, torch.device("cpu"), "fp32")
    adapter_dir = tmp_path / "exported"
    peft_model.decoder.save_pretrained(str(adapter_dir), selected_adapters=["global"])
    exported = adapter_dir / "global"

    gen = b_a.open_generator()
    base_clips = gen.generate(None, "ambient pad", [-1], 0.1, tmp_path / "gen_base")
    scaled_clips = gen.generate(
        exported, "ambient pad", [7], 0.1, tmp_path / "gen_scaled", adapter_scale=0.5
    )
    gen.close()
    assert len(base_clips) == 1 and base_clips[0].is_file()
    assert len(scaled_clips) == 1 and scaled_clips[0].is_file()


def test_acestep_backend_paths_fingerprints_and_mocked_interface(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(backends_base, "_FINGERPRINT_CACHE", tmp_path / "fp_cache.json")

    # Missing model-root raises actionable ValueError.
    no_root = AceStepBackend(ModelSpec(backend="acestep", root=None, variant=""))
    with pytest.raises(ValueError, match="model-root"):
        _ = no_root.root

    # Missing checkpoint folder raises actionable FileNotFoundError.
    ace_root = tmp_path / "ACE-Step-1.5"
    ace_root.mkdir()
    backend = AceStepBackend(ModelSpec(backend="acestep", root=ace_root, variant=""))
    assert backend.key == "acestep/acestep-v15-turbo"
    with pytest.raises(FileNotFoundError, match="acestep-download"):
        backend.fingerprint()

    # Valid checkpoint dir produces deterministic fingerprint that tracks file edits.
    ckpt = ace_root / "checkpoints" / "acestep-v15-turbo"
    ckpt.mkdir(parents=True)
    weights_file = ckpt / "model.safetensors"
    weights_file.write_bytes(b"fake-acestep-weights")
    fp1 = backend.fingerprint()
    assert len(fp1) == 64
    weights_file.write_bytes(b"fake-acestep-weights-v2")
    assert backend.fingerprint() != fp1

    # Mock external `acestep` submodules to verify load_model, prepare, loss, and generator.
    class _FakeDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, *, hidden_states: torch.Tensor, **_kw: Any) -> tuple[torch.Tensor]:
            return (self.proj(hidden_states),)

    class _FakeAceModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = _FakeDecoder()
            self.null_condition_emb = torch.zeros(1, 2, 4)

    class _FakeDataset:
        def __init__(self, tensor_dir: str) -> None:
            self.items = list(Path(tensor_dir).glob("*.pt"))

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {"v": torch.tensor([float(idx)])}

    class _FakeHandler:
        def __init__(self) -> None:
            self.loaded: list[str] = []
            self.unloaded = 0
            self.scales: list[float] = []

        def initialize_service(self, **_kw: Any) -> tuple[str, bool]:
            return ("ok", True)

        def load_lora(self, path: str) -> str:
            self.loaded.append(path)
            return "✅ loaded"

        def unload_lora(self) -> None:
            self.unloaded += 1

        def set_lora_scale(self, scale: float) -> None:
            self.scales.append(scale)

    acestep_pkg = types.ModuleType("acestep")
    tv2 = types.ModuleType("acestep.training_v2")
    model_loader = types.ModuleType("acestep.training_v2.model_loader")
    model_loader.load_decoder_for_training = lambda **_kw: _FakeAceModel()  # type: ignore[attr-defined]
    model_loader.read_model_config = lambda *_a: {  # type: ignore[attr-defined]
        "timestep_mu": -0.4,
        "timestep_sigma": 1.0,
        "data_proportion": 0.0,
    }
    preprocess = types.ModuleType("acestep.training_v2.preprocess")
    preprocess.preprocess_audio_files = lambda **_kw: {"processed": 3, "total": 3}  # type: ignore[attr-defined]
    ts_mod = types.ModuleType("acestep.training_v2.timestep_sampling")
    ts_mod.apply_cfg_dropout = lambda ehs, _null, cfg_ratio: ehs * (1.0 - cfg_ratio)  # type: ignore[attr-defined]
    ts_mod.sample_timesteps = lambda **kw: (  # type: ignore[attr-defined]
        torch.full((kw["batch_size"],), 0.5, device=kw["device"], dtype=kw["dtype"]),
        None,
    )
    train_pkg = types.ModuleType("acestep.training")
    data_mod = types.ModuleType("acestep.training.data_module")
    data_mod.PreprocessedTensorDataset = _FakeDataset  # type: ignore[attr-defined]
    data_mod.collate_preprocessed_batch = lambda batch: batch  # type: ignore[attr-defined]
    safety_mod = types.ModuleType("acestep.training.path_safety")
    safety_mod.set_safe_root = lambda _p: None  # type: ignore[attr-defined]
    handler_mod = types.ModuleType("acestep.handler")
    handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    inf_mod = types.ModuleType("acestep.inference")
    inf_mod.GenerationParams = lambda **kw: kw  # type: ignore[attr-defined]
    inf_mod.GenerationConfig = lambda **kw: kw  # type: ignore[attr-defined]

    def _fake_generate(
        _dit: Any, _lm: Any, _params: Any, cfg: dict[str, Any], save_dir: str
    ) -> Any:
        out_file = Path(save_dir) / "clip.flac"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"flac")
        return types.SimpleNamespace(success=True, error="", audios=[{"path": str(out_file)}])

    inf_mod.generate_music = _fake_generate  # type: ignore[attr-defined]

    for mod_name, mod in (
        ("acestep", acestep_pkg),
        ("acestep.training_v2", tv2),
        ("acestep.training_v2.model_loader", model_loader),
        ("acestep.training_v2.preprocess", preprocess),
        ("acestep.training_v2.timestep_sampling", ts_mod),
        ("acestep.training", train_pkg),
        ("acestep.training.data_module", data_mod),
        ("acestep.training.path_safety", safety_mod),
        ("acestep.handler", handler_mod),
        ("acestep.inference", inf_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    loaded_model = backend.load_model(torch.device("cpu"), "fp32")
    rt = Runtime(
        backend=backend, model=loaded_model, device=torch.device("cpu"), dtype=torch.float32
    )
    batch = {
        "target_latents": torch.randn(2, 3, 4),
        "attention_mask": torch.ones(2, 3),
        "encoder_hidden_states": torch.randn(2, 2, 4),
        "encoder_attention_mask": torch.ones(2, 2),
        "context_latents": torch.randn(2, 3, 4),
    }
    loss = backend.loss(rt, batch, train=True, cfg_ratio=0.15)
    assert loss.ndim == 0 and torch.isfinite(loss)

    prep = backend.prepare(
        audio_dir=tmp_path, dataset_json=None, out_dir=tmp_path / "t", max_duration=30.0
    )
    assert prep.processed == 3 and prep.total == 3

    with pytest.raises(FileNotFoundError, match="fedlora-prepare"):
        backend.build_loader(tmp_path / "no_tensors", batch_size=1)
    empty_t = tmp_path / "empty_t"
    empty_t.mkdir()
    with pytest.raises(ValueError, match="no preprocessed tensors"):
        backend.build_loader(empty_t, batch_size=1)
    (empty_t / "00000.pt").write_bytes(b"x")
    assert len(backend.build_loader(empty_t, batch_size=1)) == 1

    gen = backend.open_generator()
    a1 = tmp_path / "adapter1"
    a2 = tmp_path / "adapter2"
    clips1 = gen.generate(a1, "jazz", [1], 5.0, tmp_path / "g1", adapter_scale=0.8)
    clips2 = gen.generate(a2, "jazz", [-1], 5.0, tmp_path / "g2", adapter_scale=1.0)
    assert clips1[0].is_file() and clips2[0].is_file()
    assert gen.dit.unloaded == 1  # type: ignore[attr-defined]
    assert gen.dit.scales == [0.8, 1.0]  # type: ignore[attr-defined]
