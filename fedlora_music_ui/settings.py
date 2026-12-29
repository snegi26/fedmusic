"""Persisted UI settings and the commands they produce. No Toga imports: unit-testable."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

# The app bundle ships only this package, not ``fedlora_music``, so these mirror
# ``fedlora_music.backends`` defaults and the ``ClientStore`` layout.
DEFAULT_VARIANTS = {"acestep": "acestep-v15-turbo", "toy": "tiny"}


@dataclass
class Settings:
    ace_project_root: str = ""  # the model backend's install folder (ACE-Step checkout)
    python: str = ""  # runtime interpreter; blank -> <ace>/.venv/bin/python
    songs_dir: str = ""
    data_dir: str = ""
    superlink: str = "127.0.0.1:9092"
    ca_cert: str = ""
    insecure: bool = False  # local testing only: no TLS, no node auth
    epsilon_budget: float = 10.0
    min_noise_multiplier: float = 1.0
    max_dp_delta: float = 1e-5
    model_backend: str = "acestep"
    model_variant: str = ""  # blank -> the backend's default
    runtime_port: int = 9094

    # -- persistence ---------------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> Settings:
        if not path.is_file():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(path)

    # -- derived paths -------------------------------------------------------
    @property
    def ace_root(self) -> Path:
        return Path(self.ace_project_root).expanduser()

    @property
    def data(self) -> Path:
        return Path(self.data_dir).expanduser()

    @property
    def runtime_python(self) -> Path:
        if self.python:
            return Path(self.python).expanduser()
        return self.ace_root / ".venv" / "bin" / "python"

    @property
    def supernode_exe(self) -> Path:
        return self.runtime_python.parent / "flower-supernode"

    @property
    def key_dir(self) -> Path:
        return self.data / "keys"

    @property
    def private_key(self) -> Path:
        return self.key_dir / "supernode_key"

    @property
    def node_config_path(self) -> Path:
        return self.data / "node_config.toml"

    @property
    def variant(self) -> str:
        return self.model_variant or DEFAULT_VARIANTS.get(self.model_backend, "")

    @property
    def model_dir(self) -> Path:
        """Everything tied to the chosen base model (see ``ClientStore.model``)."""
        return self.data / "models" / self.model_backend / self.variant

    @property
    def fused_adapter_dir(self) -> Path:
        return self.model_dir / "export" / "fused_adapter"

    def model_args(self) -> list[str]:
        args = ["--model-backend", self.model_backend]
        if self.ace_project_root:
            args += ["--model-root", str(self.ace_root)]
        if self.variant:
            args += ["--model-variant", self.variant]
        return args

    # -- validation ----------------------------------------------------------
    def problems(self, action: str) -> list[str]:
        """Human-readable blockers for ``action`` in {doctor, prepare, identity, join, generate}."""
        out: list[str] = []
        if not self.data_dir and action != "doctor":
            out.append("Choose a data folder.")
        needs_model = action not in {"identity", "doctor"} and self.model_backend == "acestep"
        if needs_model and not (self.ace_root / "checkpoints").is_dir():
            out.append("ACE-Step folder must contain 'checkpoints' (run acestep-download).")
        if not self.runtime_python.is_file():
            out.append(f"Python runtime not found at {self.runtime_python}.")
        if action == "prepare" and not Path(self.songs_dir).expanduser().is_dir():
            out.append("Choose the folder with your songs.")
        if action == "join":
            if not self.supernode_exe.is_file():
                out.append(f"flower-supernode not found next to {self.runtime_python}.")
            if not (self.model_dir / "tensors").is_dir():
                out.append("Prepare your songs first.")
            host, sep, port = self.superlink.rpartition(":")
            if not (sep and host.strip() and port.isdigit() and 1 <= int(port) <= 65535):
                out.append(
                    "Server address must be in 'host:port' format (e.g. fl.example.org:9092)."
                )
            if not (1 <= int(self.runtime_port) <= 65535):
                out.append("Local runtime port must be between 1 and 65535.")
            if not self.insecure:
                if not Path(self.ca_cert).expanduser().is_file():
                    out.append("Choose the server's CA certificate (or enable local testing).")
                if not self.private_key.is_file():
                    out.append("Create your identity key and send it to the operator.")
                elif os.name == "posix" and (self.private_key.stat().st_mode & 0o077):
                    out.append(
                        f"Private key {self.private_key} has overly permissive permissions "
                        f"(run `chmod 600 {self.private_key}`)."
                    )
            if self.epsilon_budget <= 0:
                out.append("Max total ε must be > 0.")
            if self.min_noise_multiplier <= 0:
                out.append("Minimum noise must be > 0.")
            if not (0.0 < self.max_dp_delta < 1.0):
                out.append("Max δ must be in (0, 1).")
        if action == "generate" and not (self.fused_adapter_dir / "adapter_config.json").is_file():
            out.append("No personalised model yet: join and complete at least one round.")
        return out


def child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # unsupported MPS ops -> CPU
    return env


def _toml_str(value: str) -> str:
    return json.dumps(value)  # JSON string escapes are valid TOML basic strings


def write_node_config(s: Settings) -> Path:
    """Client-owned policy handed to the ClientApp via ``--node-config <file>.toml``."""
    lines = [
        f"data-dir = {_toml_str(str(s.data.resolve()))}",
        *([f"model-root = {_toml_str(str(s.ace_root.resolve()))}"] if s.ace_project_root else []),
        # Run only the model this client set up, whatever the operator asks for.
        f"allowed-backends = {_toml_str(s.model_backend)}",
        f"epsilon-budget = {float(s.epsilon_budget)!r}",
        f"min-noise-multiplier = {float(s.min_noise_multiplier)!r}",
        f"max-dp-delta = {float(s.max_dp_delta)!r}",
    ]
    s.data.mkdir(parents=True, exist_ok=True)
    tmp = s.node_config_path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(s.node_config_path)
    return s.node_config_path


def doctor_cmd(s: Settings) -> list[str]:
    cmd = [str(s.runtime_python), "-m", "fedlora_music.doctor"]
    if s.model_backend == "acestep" and s.ace_project_root:
        cmd += ["--model-root", str(s.ace_root)]
        if s.variant:
            cmd += ["--model-variant", s.variant]
    if s.data_dir:
        cmd += ["--client-dir", str(s.data)]
    if s.node_config_path.is_file():
        cmd += ["--node-config", str(s.node_config_path)]
    return cmd


def prepare_cmd(s: Settings) -> list[str]:
    return [
        str(s.runtime_python), "-m", "fedlora_music.prepare",
        "--audio-dir", str(Path(s.songs_dir).expanduser()),
        "--client-dir", str(s.data),
        *s.model_args(),
    ]  # fmt: skip


def identity_cmd(s: Settings) -> list[str]:
    return [str(s.runtime_python), "-m", "fedlora_music.identity", "--out-dir", str(s.key_dir)]


def supernode_cmd(s: Settings) -> list[str]:
    cmd = [str(s.supernode_exe), "--superlink", s.superlink]
    if s.insecure:
        cmd.append("--insecure")
    else:
        cmd += ["--root-certificates", str(Path(s.ca_cert).expanduser())]
        cmd += ["--auth-supernode-private-key", str(s.private_key)]
    cmd += [
        "--node-config", str(s.node_config_path),
        "--host", "127.0.0.1",  # local runtime API: never expose on the network
        "--port", str(s.runtime_port),
    ]  # fmt: skip
    return cmd


def generate_cmd(s: Settings, caption: str, duration: float) -> list[str]:
    return [
        str(s.runtime_python), "-m", "fedlora_music.generate",
        "--client-dir", str(s.data),
        *s.model_args(),
        "--caption", caption,
        "--duration", str(duration),
    ]  # fmt: skip


@dataclass(frozen=True)
class Status:
    rounds: int
    epsilon: float
    last_loss: float | None


def read_status(s: Settings) -> Status:
    """Read local progress files only (no torch import).

    Rounds and epsilon cover every model this client has trained (the privacy ledger
    is shared); the loss is the chosen model's. Tolerates partially written lines
    so live refreshes never crash the UI.
    """
    ledger = s.data / "state" / "privacy_ledger.json"
    rounds = 0
    if ledger.is_file():
        try:
            rounds = len(
                json.loads(ledger.read_text(encoding="utf-8")).get("noise_multipliers", [])
            )
        except (OSError, ValueError, TypeError):
            rounds = 0

    def last_record(log: Path) -> dict:
        if not log.is_file():
            return {}
        try:
            lines = log.read_text(encoding="utf-8").splitlines()
        except OSError:
            return {}
        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                return rec
        return {}

    models_dir = s.data / "models"
    latest = (
        [last_record(p) for p in models_dir.glob("*/*/state/train_log.jsonl")]
        if models_dir.is_dir()
        else []
    )
    latest = [r for r in latest if r]
    epsilon = (
        float(max(latest, key=lambda r: r.get("ts", 0.0)).get("epsilon", 0.0)) if latest else 0.0
    )
    loss = last_record(s.model_dir / "state" / "train_log.jsonl").get("loss")
    return Status(rounds=rounds, epsilon=epsilon, last_loss=loss)


def open_file_cmd(path: str) -> list[str]:
    return ["open", path] if sys.platform == "darwin" else ["xdg-open", path]
