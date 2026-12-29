"""Client-local storage. Everything under a client's directory stays on that client.

Layout of a client's data folder::

    state/privacy_ledger.json         privacy spent on this client's songs (all models)
    sources.json                      which song folders fed each split (all models)
    models/<backend>/<variant>/       everything tied to one base model:
        tensors/                      training inputs from ``fedlora-prepare``
        eval/tensors/                 held-out inputs (``--split eval``)
        eval/runs/                    ``fedlora-eval`` reports
        state/                        personal adapter, local global adapter, train log
        export/fused_adapter/         the client's generation adapter

The ledger is deliberately outside ``models/``: epsilon measures what has been
revealed about the client's songs, whatever model was trained on them, so switching
models must never reset it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class ClientStore:
    """Model-independent client state."""

    root: Path

    @classmethod
    def for_partition(cls, clients_root: Path, partition_id: int) -> ClientStore:
        return cls(clients_root / f"client-{partition_id}")

    @classmethod
    def resolve(
        cls, data_dir: Path | None, clients_root: Path, node_config: Mapping[str, Any]
    ) -> ClientStore:
        """Deployment: the node's own ``data-dir``. Simulation: ``client-<partition-id>``."""
        if data_dir is not None:
            return cls(data_dir)
        if "partition-id" in node_config:
            return cls.for_partition(clients_root, int(node_config["partition-id"]))
        raise ValueError(
            "node config must set `data-dir` (deployment) or `partition-id` (simulation)"
        )

    def model(self, key: str) -> ModelStore:
        """Storage for one base model; ``key`` is ``<backend>/<variant>``."""
        return ModelStore(self.root / "models" / key)

    @property
    def ledger_path(self) -> Path:
        return self.root / "state" / "privacy_ledger.json"

    @property
    def sources_path(self) -> Path:
        """Local record of which audio folder fed each split (for ``fedlora-eval``)."""
        return self.root / "sources.json"

    def load_sources(self) -> dict[str, str]:
        if not self.sources_path.is_file():
            return {}
        return dict(json.loads(self.sources_path.read_text(encoding="utf-8")))

    def record_source(self, split: str, audio_dir: Path) -> None:
        sources = {**self.load_sources(), split: str(audio_dir)}
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.sources_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sources, indent=2), encoding="utf-8")
        tmp.replace(self.sources_path)

    def cleanup_stale_tmp(self) -> int:
        """Remove orphaned ``*.tmp`` files left behind by an interrupted write."""
        removed = 0
        for folder in (self.root, self.root / "state"):
            if not folder.is_dir():
                continue
            for p in folder.glob("*.tmp"):
                p.unlink(missing_ok=True)
                removed += 1
        return removed


@dataclass(frozen=True)
class ModelStore:
    """State for one base model. Adapters only fit the model they were trained on."""

    root: Path

    @property
    def tensor_dir(self) -> Path:
        """Backend-specific training inputs produced locally by ``fedlora-prepare``."""
        return self.root / "tensors"

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

    @property
    def personal_adapter_path(self) -> Path:
        return self.state_dir / "personal_adapter.safetensors"

    @property
    def local_global_path(self) -> Path:
        return self.state_dir / "global_adapter_local.safetensors"

    @property
    def fused_adapter_dir(self) -> Path:
        """Ready-to-load adapter = latest global + personal (the client's model)."""
        return self.root / "export" / "fused_adapter"

    @property
    def log_path(self) -> Path:
        return self.state_dir / "train_log.jsonl"

    @property
    def eval_dir(self) -> Path:
        """Held-out data and evaluation reports. Never used for training, never sent."""
        return self.root / "eval"

    @property
    def eval_tensor_dir(self) -> Path:
        """Held-out inputs from ``fedlora-prepare --split eval``."""
        return self.eval_dir / "tensors"

    def load_tensors(self, path: Path) -> dict[str, torch.Tensor] | None:
        from safetensors.torch import load_file

        return load_file(str(path)) if path.is_file() else None

    def save_tensors(self, path: Path, state: dict[str, torch.Tensor]) -> None:
        from safetensors.torch import save_file

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        save_file({k: v.contiguous() for k, v in state.items()}, str(tmp))
        tmp.replace(path)

    def append_log(self, record: dict[str, object]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.time(), **record}) + "\n")

    def cleanup_stale_tmp(self) -> int:
        """Remove orphaned ``*.tmp`` files in this model's state directory."""
        if not self.state_dir.is_dir():
            return 0
        removed = 0
        for p in self.state_dir.glob("*.tmp"):
            p.unlink(missing_ok=True)
            removed += 1
        return removed

    def last_completed_round(self) -> int:
        """Return the last valid logged round number, or 0 if no rounds completed."""
        if not self.log_path.is_file():
            return 0
        last = 0
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            rnd = rec.get("round")
            if isinstance(rnd, int) and rnd > last:
                last = rnd
        return last
