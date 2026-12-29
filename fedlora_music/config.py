"""Typed configuration.

Two sources, with different trust:

* **Run config** (``[tool.flwr.app.config]``) - set by whoever submits the run,
  i.e. the federation operator. Shared by all clients.
* **Node config** (``flower-supernode --node-config``) - set by the client on its
  own machine. Holds local paths, the client's privacy floor and the model backends
  it is willing to run. The run config can make privacy stricter than the node's
  floor, never looser, and can only pick a backend the node allows.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AdapterSpec:
    """Shape of the two LoRA adapters. Hashable so it can key the model cache."""

    target_modules: tuple[str, ...]
    global_rank: int
    global_alpha: int
    personal_rank: int
    personal_alpha: int
    lora_dropout: float
    freeze_global_a: bool

    def __post_init__(self) -> None:
        if not self.target_modules:
            raise ValueError(
                "target-modules must name at least one module (e.g. 'q_proj,k_proj,v_proj,o_proj')"
            )
        for name, value in (
            ("global-rank", self.global_rank),
            ("global-alpha", self.global_alpha),
            ("personal-rank", self.personal_rank),
            ("personal-alpha", self.personal_alpha),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")
        if not (0.0 <= self.lora_dropout < 1.0) or math.isnan(self.lora_dropout):
            raise ValueError(f"lora-dropout must be in [0, 1), got {self.lora_dropout}")


# Backends shipped with this package. Only these run unless a client's node config
# lists others in ``allowed-backends`` (see ``LocalPolicy``).
BUILTIN_BACKENDS: frozenset[str] = frozenset({"acestep", "toy"})


def _legacy_root(cfg: Mapping[str, Any]) -> Any:
    """``model-root``, falling back to the pre-backend key ``ace-project-root``."""
    return cfg.get("model-root") or cfg.get("ace-project-root") or None


def _require(rc: Mapping[str, Any], key: str) -> Any:
    if key not in rc:
        raise KeyError(
            f"missing required run config key {key!r}; set it under [tool.flwr.app.config] "
            "or pass --run-config"
        )
    return rc[key]


@dataclass(frozen=True)
class ModelSpec:
    """Which base model to load. Hashable so it can key the model cache.

    ``backend`` names a model backend (see ``fedlora_music.backends``). ``root`` is
    the backend's install folder (ACE-Step: the checkout that holds ``checkpoints/``)
    and ``variant`` a model inside it; an empty variant means the backend's default.
    """

    backend: str
    root: Path | None
    variant: str
    adapters: AdapterSpec | None = None  # not needed to prepare data or generate

    def __post_init__(self) -> None:
        if not self.backend or not self.backend.strip():
            raise ValueError(
                "model-backend must be a non-empty backend name (e.g. 'acestep', 'toy')"
            )


@dataclass(frozen=True)
class PrivacySpec:
    """Client-level differential privacy parameters (applied on the client)."""

    clip_norm: float
    noise_multiplier: float
    delta: float
    epsilon_budget: float

    def __post_init__(self) -> None:
        if self.clip_norm <= 0 or math.isnan(self.clip_norm) or math.isinf(self.clip_norm):
            raise ValueError(f"dp-clip-norm must be finite and > 0, got {self.clip_norm}")
        if (
            self.noise_multiplier <= 0
            or math.isnan(self.noise_multiplier)
            or math.isinf(self.noise_multiplier)
        ):
            raise ValueError("dp-noise-multiplier must be finite and > 0 (0 would disable DP)")
        if not (0.0 < self.delta < 1.0) or math.isnan(self.delta):
            raise ValueError(f"dp-delta must be in (0, 1), got {self.delta}")
        if self.epsilon_budget <= 0 or math.isnan(self.epsilon_budget):
            raise ValueError(f"dp-epsilon-budget must be > 0, got {self.epsilon_budget}")


@dataclass(frozen=True)
class TrainSpec:
    local_steps: int
    batch_size: int
    lr_global: float
    lr_personal: float
    grad_clip: float
    cfg_ratio: float

    def __post_init__(self) -> None:
        if self.local_steps <= 0:
            raise ValueError(f"local-steps must be > 0, got {self.local_steps}")
        if self.batch_size <= 0:
            raise ValueError(f"batch-size must be > 0, got {self.batch_size}")
        for name, value in (
            ("lr-global", self.lr_global),
            ("lr-personal", self.lr_personal),
            ("grad-clip", self.grad_clip),
        ):
            if value <= 0 or math.isnan(value) or math.isinf(value):
                raise ValueError(f"{name} must be finite and > 0, got {value}")
        if not (0.0 <= self.cfg_ratio <= 1.0) or math.isnan(self.cfg_ratio):
            raise ValueError(f"cfg-ratio must be in [0, 1], got {self.cfg_ratio}")


@dataclass(frozen=True)
class FedLoRAConfig:
    model: ModelSpec
    privacy: PrivacySpec
    train: TrainSpec
    clients_root: Path
    server_output_dir: Path
    num_server_rounds: int
    fraction_train: float
    min_train_nodes: int
    min_available_nodes: int
    seed: int
    resume: bool = False
    aggregation_method: str = "mean"
    aggregation_trim_ratio: float = 0.2

    def __post_init__(self) -> None:
        from fedlora_music.aggregation import validate_aggregation_config

        if self.num_server_rounds <= 0:
            raise ValueError(f"num-server-rounds must be > 0, got {self.num_server_rounds}")
        if not (0.0 < self.fraction_train <= 1.0) or math.isnan(self.fraction_train):
            raise ValueError(f"fraction-train must be in (0, 1], got {self.fraction_train}")
        if self.min_train_nodes <= 0:
            raise ValueError(f"min-train-nodes must be > 0, got {self.min_train_nodes}")
        if self.min_available_nodes < self.min_train_nodes:
            raise ValueError(
                f"min-available-nodes ({self.min_available_nodes}) must be >= "
                f"min-train-nodes ({self.min_train_nodes})"
            )
        validate_aggregation_config(self.aggregation_method, self.aggregation_trim_ratio)

    @classmethod
    def from_run_config(cls, rc: Mapping[str, Any]) -> FedLoRAConfig:
        adapters = AdapterSpec(
            target_modules=tuple(
                m.strip() for m in str(_require(rc, "target-modules")).split(",") if m.strip()
            ),
            global_rank=int(_require(rc, "global-rank")),
            global_alpha=int(_require(rc, "global-alpha")),
            personal_rank=int(_require(rc, "personal-rank")),
            personal_alpha=int(_require(rc, "personal-alpha")),
            lora_dropout=float(_require(rc, "lora-dropout")),
            freeze_global_a=bool(_require(rc, "freeze-global-a")),
        )
        root = _legacy_root(rc)
        return cls(
            model=ModelSpec(
                backend=str(rc.get("model-backend", "acestep")),
                root=Path(str(root)).expanduser().resolve() if root else None,
                variant=str(rc.get("model-variant", "")),
                adapters=adapters,
            ),
            privacy=PrivacySpec(
                clip_norm=float(_require(rc, "dp-clip-norm")),
                noise_multiplier=float(_require(rc, "dp-noise-multiplier")),
                delta=float(_require(rc, "dp-delta")),
                epsilon_budget=float(_require(rc, "dp-epsilon-budget")),
            ),
            train=TrainSpec(
                local_steps=int(_require(rc, "local-steps")),
                batch_size=int(_require(rc, "batch-size")),
                lr_global=float(_require(rc, "lr-global")),
                lr_personal=float(_require(rc, "lr-personal")),
                grad_clip=float(_require(rc, "grad-clip")),
                cfg_ratio=float(_require(rc, "cfg-ratio")),
            ),
            clients_root=Path(str(_require(rc, "clients-root"))).expanduser().resolve(),
            server_output_dir=Path(str(_require(rc, "server-output-dir"))).expanduser().resolve(),
            num_server_rounds=int(_require(rc, "num-server-rounds")),
            fraction_train=float(_require(rc, "fraction-train")),
            min_train_nodes=int(_require(rc, "min-train-nodes")),
            min_available_nodes=int(_require(rc, "min-available-nodes")),
            seed=int(_require(rc, "seed")),
            resume=bool(rc.get("resume", False)),
            aggregation_method=str(rc.get("aggregation-method", "mean")),
            aggregation_trim_ratio=float(rc.get("aggregation-trim-ratio", 0.2)),
        )


@dataclass(frozen=True)
class LocalPolicy:
    """Client-owned settings read from ``context.node_config``.

    Keys (all optional; simulation passes only ``partition-id``):
      ``data-dir``              this client's data folder (deployment mode)
      ``model-root``            local model install (``ace-project-root`` still works)
      ``allowed-backends``      comma-separated backends this client will run;
                                default: the built-in ones
      ``epsilon-budget``        max total epsilon this client will ever spend
      ``min-noise-multiplier``  lowest sigma this client accepts
      ``max-dp-delta``          largest delta this client accepts
    """

    data_dir: Path | None = None
    model_root: Path | None = None
    allowed_backends: frozenset[str] = BUILTIN_BACKENDS
    epsilon_budget: float | None = None
    min_noise_multiplier: float = 0.0
    max_delta: float = 1.0

    def __post_init__(self) -> None:
        if self.epsilon_budget is not None and (
            self.epsilon_budget <= 0 or math.isnan(self.epsilon_budget)
        ):
            raise ValueError(f"node config epsilon-budget must be > 0, got {self.epsilon_budget}")
        if (
            self.min_noise_multiplier < 0
            or math.isnan(self.min_noise_multiplier)
            or math.isinf(self.min_noise_multiplier)
        ):
            raise ValueError(
                f"node config min-noise-multiplier must be finite and >= 0, "
                f"got {self.min_noise_multiplier}"
            )
        if not (0.0 < self.max_delta <= 1.0) or math.isnan(self.max_delta):
            raise ValueError(f"node config max-dp-delta must be in (0, 1], got {self.max_delta}")

    @classmethod
    def from_node_config(cls, nc: Mapping[str, Any]) -> LocalPolicy:
        def path(value: Any) -> Path | None:
            return Path(str(value)).expanduser().resolve() if value else None

        allowed = BUILTIN_BACKENDS
        if "allowed-backends" in nc:
            allowed = frozenset(
                b.strip() for b in str(nc["allowed-backends"]).split(",") if b.strip()
            )
        return cls(
            data_dir=path(nc.get("data-dir")),
            model_root=path(_legacy_root(nc)),
            allowed_backends=allowed,
            epsilon_budget=float(nc["epsilon-budget"]) if "epsilon-budget" in nc else None,
            min_noise_multiplier=float(nc.get("min-noise-multiplier", 0.0)),
            max_delta=float(nc.get("max-dp-delta", 1.0)),
        )

    def effective_privacy(self, run: PrivacySpec) -> PrivacySpec:
        """Take the stricter of operator and client settings on every axis."""
        budget = run.epsilon_budget
        if self.epsilon_budget is not None:
            budget = min(budget, self.epsilon_budget)
        return PrivacySpec(
            clip_norm=run.clip_norm,  # does not affect epsilon, only utility
            noise_multiplier=max(run.noise_multiplier, self.min_noise_multiplier),
            delta=min(run.delta, self.max_delta),
            epsilon_budget=budget,
        )

    def effective_model(self, run: ModelSpec) -> ModelSpec:
        """The operator's model choice, if this client allows it, with local paths.

        Checked before any backend code is imported: the run config comes from the
        operator, and naming a backend means choosing code that runs next to this
        client's data.
        """
        if run.backend not in self.allowed_backends:
            raise BackendNotAllowedError(
                f"model backend {run.backend!r} is not in this client's allowed-backends "
                f"({', '.join(sorted(self.allowed_backends)) or 'none'})"
            )
        if self.model_root is None:
            return run
        return replace(run, root=self.model_root)


class BackendNotAllowedError(PermissionError):
    """The operator asked for a model backend the client has not allowed."""
