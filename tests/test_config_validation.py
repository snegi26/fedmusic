"""Tests for configuration validation, error messages, and LocalPolicy precedence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fedlora_music.config import (
    AdapterSpec,
    BackendNotAllowedError,
    FedLoRAConfig,
    LocalPolicy,
    ModelSpec,
    PrivacySpec,
)
from fedlora_music.store import ClientStore


def test_adapter_spec_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="target-modules"):
        AdapterSpec((), 4, 4, 2, 2, 0.0, True)

    with pytest.raises(ValueError, match="global-rank"):
        AdapterSpec(("q_proj",), 0, 4, 2, 2, 0.0, True)

    with pytest.raises(ValueError, match="personal-rank"):
        AdapterSpec(("q_proj",), 4, 4, -1, 2, 0.0, True)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"clip_norm": 0.0, "noise_multiplier": 1.0, "delta": 1e-5, "epsilon_budget": 10.0},
            "clip",
        ),
        (
            {"clip_norm": -1.0, "noise_multiplier": 1.0, "delta": 1e-5, "epsilon_budget": 10.0},
            "clip",
        ),
        (
            {"clip_norm": 0.1, "noise_multiplier": 0.0, "delta": 1e-5, "epsilon_budget": 10.0},
            "noise-multiplier",
        ),
        (
            {"clip_norm": 0.1, "noise_multiplier": -2.0, "delta": 1e-5, "epsilon_budget": 10.0},
            "noise-multiplier",
        ),
        (
            {"clip_norm": 0.1, "noise_multiplier": 1.0, "delta": 0.0, "epsilon_budget": 10.0},
            "dp-delta",
        ),
        (
            {"clip_norm": 0.1, "noise_multiplier": 1.0, "delta": 1.0, "epsilon_budget": 10.0},
            "dp-delta",
        ),
    ],
)
def test_privacy_spec_rejects_invalid_values(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PrivacySpec(**kwargs)


def test_from_run_config_missing_key_raises_key_error(run_config: dict[str, Any]) -> None:
    broken = dict(run_config)
    del broken["dp-noise-multiplier"]
    with pytest.raises(KeyError, match="dp-noise-multiplier"):
        FedLoRAConfig.from_run_config(broken)


def test_from_run_config_legacy_ace_project_root_fallback(
    run_config: dict[str, Any], tmp_path: Path
) -> None:
    legacy_dir = tmp_path / "legacy-acestep"
    rc = {**run_config, "model-root": "", "ace-project-root": str(legacy_dir)}
    cfg = FedLoRAConfig.from_run_config(rc)
    assert cfg.model.root == legacy_dir.resolve()


def test_local_policy_empty_allowlist_blocks_all_backends() -> None:
    policy = LocalPolicy.from_node_config({"allowed-backends": "  , "})
    spec = ModelSpec(backend="toy", root=None, variant="")
    with pytest.raises(BackendNotAllowedError, match="none"):
        policy.effective_model(spec)


def test_client_store_resolve_requires_data_dir_or_partition_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="data-dir"):
        ClientStore.resolve(None, tmp_path, {})
