"""Vendor-neutral local device controller backing the FedLoRA Music web studio.

Coordinates local hardware introspection, client policy (``node_config.toml``),
Flower SuperNode lifecycle, local toy demo rounds, A/B multi-variant generation,
and style-safe DP weight sharing + peer FedAvg merging.
"""

from __future__ import annotations

import json
import os
import platform
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from fedlora_music import evaluate as eval_mod
from fedlora_music import identity as identity_mod
from fedlora_music import prepare as prepare_mod
from fedlora_music.adapters import StateDict, export_fused_adapter
from fedlora_music.aggregation import AGGREGATION_METHODS
from fedlora_music.backends import backend_class, backend_names, get_backend
from fedlora_music.config import (
    BUILTIN_BACKENDS,
    AdapterSpec,
    FedLoRAConfig,
    LocalPolicy,
    ModelSpec,
    PrivacySpec,
)
from fedlora_music.model import release_accelerator_memory, select_device
from fedlora_music.privacy import PrivacyLedger
from fedlora_music.security import check_private_key_permissions, redact_secrets
from fedlora_music.store import ClientStore, ModelStore
from fedlora_music_web.sharing import (
    TrustedPeerStore,
    export_safe_global_bundle,
    latest_copy_check,
    merge_global_bundles,
    preview_dp_share,
    verify_global_bundle,
)

_SAFE_SEGMENT_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
_AUDIO_EXTS = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a"})
_DEFAULT_ADAPTERS = AdapterSpec(
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    global_rank=16,
    global_alpha=16,
    personal_rank=8,
    personal_alpha=8,
    lora_dropout=0.0,
    freeze_global_a=True,
)


def _safe_segment(value: str, label: str) -> str:
    if not value or value in {".", ".."} or any(ch not in _SAFE_SEGMENT_CHARS for ch in value):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def hardware_info() -> dict[str, Any]:
    """Vendor-neutral accelerator and host platform report."""
    device = select_device()
    accel_name = "CPU"
    vendor = "CPU"
    precision = "fp32"
    if device.type == "cuda":
        accel_name = torch.cuda.get_device_name(0)
        vendor = "AMD ROCm" if getattr(torch.version, "hip", None) else "NVIDIA CUDA"
        precision = "bf16" if torch.cuda.is_bf16_supported() else "fp32"
    elif device.type == "mps":
        accel_name = "Apple Silicon MPS"
        vendor = "Apple MPS"
        precision = "fp32"
    return {
        "device": device.type,
        "accelerator": accel_name,
        "vendor": vendor,
        "precision": precision,
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
    }


@dataclass
class WorkspaceConfig:
    client_dir: Path
    server_output_dir: Path
    app_dir: Path
    model_backend: str = "toy"
    model_root: Path | None = None
    model_variant: str = ""


class _SuperNodeProcess:
    """Managed local ``flower-supernode`` subprocess with bounded redacted logs."""

    def __init__(self, cmd: list[str], on_line: Any) -> None:
        self.cmd = cmd
        self.started_at = time.time()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        threading.Thread(target=self._pump, args=(on_line,), daemon=True).start()

    def _pump(self, on_line: Any) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            on_line(redact_secrets(line.rstrip()))
        code = self.proc.wait()
        on_line(f"[flower-supernode exited with code {code}]")

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    def stop(self, timeout: float = 8.0) -> None:
        if not self.running:
            return
        try:
            pgid = os.getpgid(self.proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                return


class LocalStudioService:
    """Stateful local controller for one device workspace."""

    def __init__(
        self,
        *,
        client_dir: Path,
        server_output_dir: Path,
        app_dir: Path | None = None,
        model_backend: str = "toy",
        model_root: Path | None = None,
        model_variant: str = "",
    ) -> None:
        self._lock = threading.RLock()
        self.cfg = WorkspaceConfig(
            client_dir=client_dir.expanduser().resolve(),
            server_output_dir=server_output_dir.expanduser().resolve(),
            app_dir=(app_dir or Path.cwd()).expanduser().resolve(),
            model_backend=model_backend,
            model_root=model_root.expanduser().resolve() if model_root else None,
            model_variant=model_variant,
        )
        self._logs: deque[str] = deque(maxlen=400)
        self._node: _SuperNodeProcess | None = None
        self._superlink_addr: str | None = None

    def _log(self, message: str) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] {redact_secrets(message)}")

    @property
    def store(self) -> ClientStore:
        return ClientStore(self.cfg.client_dir)

    @property
    def node_config_path(self) -> Path:
        return self.cfg.client_dir / "node_config.toml"

    @property
    def exports_dir(self) -> Path:
        return self.cfg.client_dir / "shared_exports"

    def _app_adapters(self) -> AdapterSpec:
        pyproject = self.cfg.app_dir / "pyproject.toml"
        if pyproject.is_file():
            try:
                app_cfg = eval_mod.load_app_config(self.cfg.app_dir)
                if app_cfg.model.adapters is not None:
                    return app_cfg.model.adapters
            except Exception:
                pass
        return _DEFAULT_ADAPTERS

    def _app_privacy_defaults(self) -> PrivacySpec:
        pyproject = self.cfg.app_dir / "pyproject.toml"
        if pyproject.is_file():
            try:
                return eval_mod.load_app_config(self.cfg.app_dir).privacy
            except Exception:
                pass
        return PrivacySpec(clip_norm=0.05, noise_multiplier=4.0, delta=1e-5, epsilon_budget=20.0)

    def model_spec(self, *, with_adapters: bool = False) -> ModelSpec:
        return ModelSpec(
            backend=self.cfg.model_backend,
            root=self.cfg.model_root,
            variant=self.cfg.model_variant,
            adapters=self._app_adapters() if with_adapters else None,
        )

    def model_meta(self) -> dict[str, Any]:
        spec = self.model_spec()
        cls = backend_class(spec.backend)
        backend = cls(spec)
        fp: str | None = None
        fp_error: str | None = None
        try:
            fp = backend.fingerprint()
        except (FileNotFoundError, ValueError) as exc:
            fp_error = str(exc)
        return {
            "backend": spec.backend,
            "variant": backend.variant,
            "key": backend.key,
            "weights_license": backend.weights_license,
            "fingerprint": fp,
            "fingerprint_error": fp_error,
        }

    def local_store(self) -> ModelStore:
        return self.store.model(self.model_meta()["key"])

    # -- policy & workspace --------------------------------------------------

    def read_policy(self) -> tuple[LocalPolicy, dict[str, Any]]:
        raw: dict[str, Any] = {}
        if self.node_config_path.is_file():
            try:
                raw = tomllib.loads(self.node_config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = {}
        policy = LocalPolicy.from_node_config(raw)
        defaults = self._app_privacy_defaults()
        eff = policy.effective_privacy(defaults)
        return policy, {
            "epsilon_budget": policy.epsilon_budget
            if policy.epsilon_budget is not None
            else defaults.epsilon_budget,
            "min_noise_multiplier": policy.min_noise_multiplier or defaults.noise_multiplier,
            "max_dp_delta": policy.max_delta if "max-dp-delta" in raw else defaults.delta,
            "clip_norm": float(raw.get("dp-clip-norm", defaults.clip_norm)),
            "allowed_backends": sorted(policy.allowed_backends),
            "effective_privacy": {
                "clip_norm": eff.clip_norm,
                "noise_multiplier": eff.noise_multiplier,
                "delta": eff.delta,
                "epsilon_budget": eff.epsilon_budget,
            },
            "config_exists": self.node_config_path.is_file(),
        }

    def update_policy(
        self,
        *,
        epsilon_budget: float,
        min_noise_multiplier: float,
        max_dp_delta: float,
        allowed_backends: Sequence[str],
        clip_norm: float | None = None,
    ) -> dict[str, Any]:
        cleaned_backends = [b.strip() for b in allowed_backends if b.strip()]
        if not cleaned_backends:
            raise ValueError("allowed_backends must include at least one backend")
        # Validate via PrivacySpec + LocalPolicy before writing.
        clip = clip_norm if clip_norm is not None else self._app_privacy_defaults().clip_norm
        PrivacySpec(
            clip_norm=clip,
            noise_multiplier=min_noise_multiplier,
            delta=max_dp_delta,
            epsilon_budget=epsilon_budget,
        )
        LocalPolicy(
            data_dir=self.cfg.client_dir,
            model_root=self.cfg.model_root,
            allowed_backends=frozenset(cleaned_backends),
            epsilon_budget=epsilon_budget,
            min_noise_multiplier=min_noise_multiplier,
            max_delta=max_dp_delta,
        )

        lines = [
            f"data-dir = {json.dumps(str(self.cfg.client_dir))}",
            *(
                [f"model-root = {json.dumps(str(self.cfg.model_root))}"]
                if self.cfg.model_root is not None
                else []
            ),
            f"allowed-backends = {json.dumps(','.join(cleaned_backends))}",
            f"epsilon-budget = {float(epsilon_budget)!r}",
            f"min-noise-multiplier = {float(min_noise_multiplier)!r}",
            f"max-dp-delta = {float(max_dp_delta)!r}",
            f"dp-clip-norm = {float(clip)!r}",
        ]
        self.cfg.client_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.node_config_path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(self.node_config_path)
        self._log(
            f"Updated local privacy policy: eps<={epsilon_budget:g}, "
            f"sigma>={min_noise_multiplier:g}, delta<={max_dp_delta:g}, "
            f"backends={','.join(cleaned_backends)}"
        )
        _, summary = self.read_policy()
        return summary

    def update_workspace(
        self,
        *,
        client_dir: str | None = None,
        server_output_dir: str | None = None,
        model_backend: str | None = None,
        model_root: str | None = None,
        model_variant: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if model_backend is not None:
                if model_backend not in backend_names():
                    installed = ", ".join(backend_names())
                    raise ValueError(f"unknown backend {model_backend!r}; installed: {installed}")
                self.cfg.model_backend = model_backend
            if client_dir is not None and client_dir.strip():
                self.cfg.client_dir = Path(client_dir).expanduser().resolve()
            if server_output_dir is not None and server_output_dir.strip():
                self.cfg.server_output_dir = Path(server_output_dir).expanduser().resolve()
            if model_root is not None:
                self.cfg.model_root = (
                    Path(model_root).expanduser().resolve() if model_root.strip() else None
                )
            if model_variant is not None:
                self.cfg.model_variant = model_variant.strip()
        self._log(
            f"Workspace updated: backend={self.cfg.model_backend}, client={self.cfg.client_dir}"
        )
        return self.overview()

    # -- overview & logs -----------------------------------------------------

    def _read_train_log(self, local: ModelStore) -> list[dict[str, Any]]:
        if not local.log_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in local.log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                rows.append(rec)
        return rows[-50:]

    def overview(self) -> dict[str, Any]:
        _policy, policy_dict = self.read_policy()
        meta = self.model_meta()
        local = self.store.model(meta["key"])
        ledger = PrivacyLedger.load(self.store.ledger_path)
        delta = policy_dict["max_dp_delta"]
        eps_spent = ledger.epsilon(delta)
        budget = policy_dict["epsilon_budget"]
        rounds_log = self._read_train_log(local)

        key_path = self.cfg.client_dir / "keys" / identity_mod.KEY_NAME
        pub_path = self.cfg.client_dir / "keys" / f"{identity_mod.KEY_NAME}.pub"
        pub_text = pub_path.read_text(encoding="utf-8").strip() if pub_path.is_file() else None
        key_fp: str | None = None
        if pub_text:
            try:
                key_fp = identity_mod.public_key_fingerprint(pub_text)
            except ValueError:
                key_fp = None
        key_perms_ok = False
        if key_path.is_file():
            try:
                check_private_key_permissions(key_path)
                key_perms_ok = True
            except PermissionError:
                key_perms_ok = False

        return {
            "hardware": hardware_info(),
            "available_backends": backend_names(),
            "builtin_backends": sorted(BUILTIN_BACKENDS),
            "aggregation_methods": list(AGGREGATION_METHODS),
            "workspace": {
                "client_dir": str(self.cfg.client_dir),
                "server_output_dir": str(self.cfg.server_output_dir),
                "model_backend": self.cfg.model_backend,
                "model_root": str(self.cfg.model_root) if self.cfg.model_root else "",
                "model_variant": self.cfg.model_variant,
            },
            "model": meta,
            "policy": policy_dict,
            "privacy": {
                "releases": ledger.releases,
                "noise_multipliers": list(ledger.noise_multipliers),
                "epsilon_spent": eps_spent,
                "epsilon_budget": budget,
                "budget_ratio": min(1.0, eps_spent / budget) if budget > 0 else 1.0,
                "budget_exhausted": eps_spent >= budget,
                "delta": delta,
            },
            "adapters": {
                "has_tensors": local.tensor_dir.is_dir() and any(local.tensor_dir.glob("*.pt")),
                "has_local_global": local.local_global_path.is_file(),
                "has_personal": local.personal_adapter_path.is_file(),
                "has_fused": (local.fused_adapter_dir / "adapter_config.json").is_file(),
                "has_server_global": (
                    self.cfg.server_output_dir / "global_adapter.safetensors"
                ).is_file(),
            },
            "personal_profiles": {
                "active": local.active_personal_profile(),
                "profiles": local.list_personal_profiles(),
            },
            "trusted_peers": self.trusted_peers.list_peers(),
            "library": self.list_library(),
            "copy_check": latest_copy_check(local),
            "federation": {
                "joined": bool(self._node and self._node.running),
                "superlink": self._superlink_addr,
                "has_identity": key_path.is_file(),
                "key_permissions_ok": key_perms_ok,
                "public_key": pub_text,
                "key_fingerprint": key_fp,
            },
            "rounds": rounds_log,
            "studio_runs": self.list_studio_runs()[:8],
        }

    def get_logs(self) -> list[str]:
        return list(self._logs)

    # -- federation & local demo round ---------------------------------------

    def ensure_identity(self) -> dict[str, Any]:
        priv, pub = identity_mod.ensure_identity(self.cfg.client_dir / "keys")
        fp = identity_mod.public_key_fingerprint(pub)
        self._log(f"SuperNode identity ready at {priv} (0600, {fp[:20]}...)")
        return {"private_key_path": str(priv), "public_key": pub, "key_fingerprint": fp}

    def join_federation(
        self,
        *,
        superlink: str,
        ca_cert: str = "",
        insecure: bool = False,
        runtime_port: int = 9094,
    ) -> dict[str, Any]:
        with self._lock:
            if self._node and self._node.running:
                raise RuntimeError("already joined a federation; leave first before rejoining")
            host, sep, port = superlink.rpartition(":")
            if not (sep and host.strip() and port.isdigit() and 1 <= int(port) <= 65535):
                raise ValueError("superlink must be in 'host:port' format")
            if not (1 <= int(runtime_port) <= 65535):
                raise ValueError("runtime_port must be between 1 and 65535")

            exe = Path(sys.executable).parent / "flower-supernode"
            supernode_bin = str(exe) if exe.is_file() else shutil.which("flower-supernode")
            if not supernode_bin:
                raise FileNotFoundError("flower-supernode executable not found in this environment")

            # Ensure node_config.toml exists with current policy before joining.
            if not self.node_config_path.is_file():
                _, p = self.read_policy()
                self.update_policy(
                    epsilon_budget=p["epsilon_budget"],
                    min_noise_multiplier=p["min_noise_multiplier"],
                    max_dp_delta=p["max_dp_delta"],
                    allowed_backends=p["allowed_backends"],
                    clip_norm=p["clip_norm"],
                )

            cmd = [supernode_bin, "--superlink", superlink]
            if insecure:
                cmd.append("--insecure")
            else:
                ca_path = Path(ca_cert).expanduser().resolve()
                if not ca_path.is_file():
                    raise FileNotFoundError(f"CA certificate not found: {ca_path}")
                key_path = self.cfg.client_dir / "keys" / identity_mod.KEY_NAME
                check_private_key_permissions(key_path)
                cmd += [
                    "--root-certificates",
                    str(ca_path),
                    "--auth-supernode-private-key",
                    str(key_path),
                ]
            cmd += [
                "--node-config",
                str(self.node_config_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(runtime_port),
            ]
            self._node = _SuperNodeProcess(cmd, self._log)
            self._superlink_addr = superlink
            self._log(f"Started flower-supernode targeting {superlink} (insecure={insecure})")
            return {"joined": True, "superlink": superlink}

    def leave_federation(self) -> dict[str, Any]:
        with self._lock:
            if self._node is not None:
                self._node.stop()
                self._node = None
            self._superlink_addr = None
        self._log("Stopped flower-supernode")
        return {"joined": False}

    def run_demo_round(self) -> dict[str, Any]:
        """Run one local DP round on the ``toy`` backend for end-to-end verification."""
        if self.cfg.model_backend != "toy":
            raise ValueError(
                "local demo round is only available on the 'toy' backend; "
                "switch backend to 'toy' or join a SuperLink for ACE-Step"
            )
        from flwr.app import ConfigRecord, Context, Message, RecordDict
        from flwr.supercore.task_identity import TaskIdentity

        from fedlora_music import client_app, server_app

        with self._lock:
            local = self.local_store()
            if not (local.tensor_dir.is_dir() and any(local.tensor_dir.glob("*.pt"))):
                songs_dir = self.cfg.client_dir / "demo_songs"
                songs_dir.mkdir(parents=True, exist_ok=True)
                for idx in range(3):
                    (songs_dir / f"studio_demo_{idx}.wav").write_bytes(
                        f"fedlora-web-demo-track-{idx}".encode()
                    )
                prepare_mod.main(
                    [
                        "--model-backend",
                        "toy",
                        "--audio-dir",
                        str(songs_dir),
                        "--client-dir",
                        str(self.cfg.client_dir),
                    ]
                )

            policy, p_dict = self.read_policy()
            adapters = self._app_adapters()
            rc: dict[str, Any] = {
                "model-backend": "toy",
                "model-root": "",
                "model-variant": self.cfg.model_variant,
                "clients-root": str(self.cfg.client_dir.parent),
                "server-output-dir": str(self.cfg.server_output_dir),
                "num-server-rounds": 1,
                "fraction-train": 1.0,
                "min-train-nodes": 1,
                "min-available-nodes": 1,
                "seed": 1234,
                "target-modules": ",".join(adapters.target_modules),
                "global-rank": adapters.global_rank,
                "global-alpha": adapters.global_alpha,
                "personal-rank": adapters.personal_rank,
                "personal-alpha": adapters.personal_alpha,
                "lora-dropout": adapters.lora_dropout,
                "freeze-global-a": adapters.freeze_global_a,
                "local-steps": 4,
                "batch-size": 1,
                "lr-global": 1e-2,
                "lr-personal": 2e-2,
                "grad-clip": 1.0,
                "cfg-ratio": 0.0,
                "dp-clip-norm": p_dict["clip_norm"],
                "dp-noise-multiplier": p_dict["min_noise_multiplier"],
                "dp-delta": p_dict["max_dp_delta"],
                "dp-epsilon-budget": p_dict["epsilon_budget"],
            }
            cfg = FedLoRAConfig.from_run_config(rc)
            backend = get_backend(cfg.model)

            # Start from server global adapter if present, else seeded initial global adapter.
            server_global = self.cfg.server_output_dir / "global_adapter.safetensors"
            if server_global.is_file():
                from flwr.app import ArrayRecord

                arrays = ArrayRecord(torch_state_dict=load_file(str(server_global)))
            else:
                arrays = server_app.initial_global_adapter(cfg)

            prev_tid = getattr(TaskIdentity, "_task_id", None)
            prev_rid = getattr(TaskIdentity, "_run_id", None)
            prev_nid = getattr(TaskIdentity, "_node_id", None)
            TaskIdentity._task_id = 1
            TaskIdentity._run_id = 1
            TaskIdentity._node_id = 1
            try:
                rnd = local.last_completed_round() + 1
                msg = Message(
                    content=RecordDict(
                        {
                            "arrays": arrays,
                            "config": ConfigRecord(
                                {
                                    "server-round": rnd,
                                    client_app.FINGERPRINT_KEY: backend.fingerprint(),
                                }
                            ),
                        }
                    ),
                    dst_node_id=1,
                    message_type="train",
                )
                node_cfg: dict[str, Any] = {
                    "data-dir": str(self.cfg.client_dir),
                    "allowed-backends": ",".join(sorted(policy.allowed_backends)),
                    "epsilon-budget": p_dict["epsilon_budget"],
                    "min-noise-multiplier": p_dict["min_noise_multiplier"],
                    "max-dp-delta": p_dict["max_dp_delta"],
                }
                ctx = Context(
                    run_id=1, node_id=1, node_config=node_cfg, state=RecordDict(), run_config=rc
                )
                reply = client_app.train(msg, ctx)
            finally:
                TaskIdentity._task_id = prev_tid
                TaskIdentity._run_id = prev_rid
                TaskIdentity._node_id = prev_nid

            if reply.has_error():
                raise PermissionError(f"Round refused ({reply.error.code}): {reply.error.message}")

            # Persist the DP-noised global update into server_output_dir for immediate inspection.
            self.cfg.server_output_dir.mkdir(parents=True, exist_ok=True)
            released = reply.content["arrays"].to_torch_state_dict()
            from safetensors.torch import save_file

            out = self.cfg.server_output_dir / "global_adapter.safetensors"
            tmp = out.with_suffix(".tmp")
            save_file({k: v.contiguous() for k, v in released.items()}, str(tmp))
            tmp.replace(out)

            eps = float(reply.content["metrics"]["epsilon"])
            self._log(f"Completed local demo DP round #{rnd} (cumulative eps={eps:.2f})")
            return {"round": rnd, "epsilon": eps, "overview": self.overview()}

    # -- style-safe weight sharing & trusted peers ---------------------------

    @property
    def trusted_peers(self) -> TrustedPeerStore:
        return TrustedPeerStore(self.cfg.client_dir / "trusted_peers.json")

    def list_trusted_peers(self) -> list[dict[str, Any]]:
        return self.trusted_peers.list_peers()

    def add_trusted_peer(self, *, name: str, public_key: str) -> dict[str, Any]:
        entry = self.trusted_peers.add_peer(name=name, public_key=public_key)
        self._log(f"Added trusted peer {entry['name']!r} ({entry['key_fingerprint'][:20]}...)")
        return entry

    def remove_trusted_peer(self, key_fingerprint: str) -> dict[str, Any]:
        removed = self.trusted_peers.remove_peer(key_fingerprint)
        if not removed:
            raise FileNotFoundError(f"trusted peer not found: {key_fingerprint}")
        self._log(f"Removed trusted peer {key_fingerprint[:20]}...")
        return {"removed": True, "peers": self.list_trusted_peers()}

    def share_preview(
        self,
        *,
        source: str = "client_dp",
        sigma: float | None = None,
        clip_norm: float | None = None,
        delta: float | None = None,
        max_copy_similarity: float | None = None,
    ) -> dict[str, Any]:
        policy, p_dict = self.read_policy()
        spec = PrivacySpec(
            clip_norm=clip_norm if clip_norm is not None else p_dict["clip_norm"],
            noise_multiplier=sigma if sigma is not None else p_dict["min_noise_multiplier"],
            delta=delta if delta is not None else p_dict["max_dp_delta"],
            epsilon_budget=p_dict["epsilon_budget"],
        )
        meta = self.model_meta()
        return preview_dp_share(
            client_dir=self.cfg.client_dir,
            model_key=meta["key"],
            source=source,
            privacy=spec,
            policy=policy,
            server_output_dir=self.cfg.server_output_dir,
            max_copy_similarity=max_copy_similarity,
        )

    def share_export(
        self,
        *,
        source: str = "client_dp",
        adapter_kind: str = "global",
        sigma: float | None = None,
        clip_norm: float | None = None,
        delta: float | None = None,
        sign: bool = True,
        max_copy_similarity: float | None = None,
    ) -> dict[str, Any]:
        policy, p_dict = self.read_policy()
        spec = PrivacySpec(
            clip_norm=clip_norm if clip_norm is not None else p_dict["clip_norm"],
            noise_multiplier=sigma if sigma is not None else p_dict["min_noise_multiplier"],
            delta=delta if delta is not None else p_dict["max_dp_delta"],
            epsilon_budget=p_dict["epsilon_budget"],
        )
        meta = self.model_meta()
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        slug = meta["key"].replace("/", "-")
        filename = f"global-dp-{slug}-{stamp}-{secrets.token_hex(3)}.tar.gz"
        out_path = self.exports_dir / filename
        bundle_path, manifest = export_safe_global_bundle(
            client_dir=self.cfg.client_dir,
            model_key=meta["key"],
            model_fingerprint=meta["fingerprint"],
            source=source,
            privacy=spec,
            policy=policy,
            out_path=out_path,
            server_output_dir=self.cfg.server_output_dir,
            adapter_kind=adapter_kind,
            sign=sign,
            max_copy_similarity=max_copy_similarity,
        )
        sig_note = "signed" if manifest.get("signature", {}).get("signed") else "unsigned"
        self._log(
            f"Exported {sig_note} style-safe global bundle {bundle_path.name} "
            f"(sha256={manifest['bundle_sha256'][:12]}, "
            f"eps_after={manifest['privacy_receipt']['epsilon_after']:.2f})"
        )
        return {
            "filename": bundle_path.name,
            "download_url": f"/api/share/download/{bundle_path.name}",
            "manifest": manifest,
        }

    def resolve_export_path(self, filename: str) -> Path:
        safe_name = _safe_segment(filename, "filename")
        root = self.exports_dir.resolve()
        target = (root / safe_name).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise FileNotFoundError(f"export bundle not found: {safe_name}")
        return target

    def verify_uploaded_bundle(
        self,
        content: bytes,
        filename: str,
        *,
        require_signed: bool = False,
        require_trusted: bool = False,
    ) -> dict[str, Any]:
        meta = self.model_meta()
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        try:
            res = verify_global_bundle(
                bundle_path=tmp_path,
                expected_model_key=meta["key"],
                expected_fingerprint=meta["fingerprint"],
                allow_mismatch=True,
                trusted_peers=self.trusted_peers,
                require_signed=require_signed,
                require_trusted=require_trusted,
            )
            res["uploaded_filename"] = filename
            return res
        finally:
            tmp_path.unlink(missing_ok=True)

    def merge_uploaded_bundles(
        self,
        files: Sequence[tuple[str, bytes]],
        *,
        install_to_client: bool = True,
        allow_mismatch: bool = False,
        method: str = "mean",
        trim_ratio: float = 0.2,
        require_signed: bool = False,
        require_trusted: bool = False,
    ) -> dict[str, Any]:
        if not files:
            raise ValueError("upload at least one verified global adapter bundle")
        meta = self.model_meta()
        tmp_dir = Path(tempfile.mkdtemp(prefix="fedlora-upload-"))
        try:
            paths: list[Path] = []
            for idx, (fname, data) in enumerate(files):
                safe = f"peer_{idx}_{Path(fname).name}"
                p = tmp_dir / safe
                p.write_bytes(data)
                paths.append(p)

            out_adapter = self.cfg.server_output_dir / "global_adapter.safetensors"
            receipt = merge_global_bundles(
                bundle_paths=paths,
                out_adapter_path=out_adapter,
                expected_model_key=meta["key"],
                expected_fingerprint=meta["fingerprint"],
                allow_mismatch=allow_mismatch,
                method=method,
                trim_ratio=trim_ratio,
                trusted_peers=self.trusted_peers,
                require_signed=require_signed,
                require_trusted=require_trusted,
            )

            # Optionally install into client global slot and re-fuse with personal adapter.
            re_fused = False
            if install_to_client:
                local = self.store.model(meta["key"])
                merged_state = load_file(str(out_adapter))
                local.save_tensors(local.local_global_path, merged_state)
                personal = local.load_tensors(local.personal_adapter_path)
                if personal is not None:
                    spec = self.model_spec(with_adapters=True)
                    backend = get_backend(spec)
                    assert spec.adapters is not None
                    export_fused_adapter(
                        merged_state,
                        personal,
                        spec.adapters,
                        local.fused_adapter_dir,
                        root=backend.adapter_root,
                    )
                    re_fused = True

            receipt["installed_to_client"] = install_to_client
            receipt["re_fused_with_personal"] = re_fused
            self._log(
                f"Merged {receipt['peer_count']} peer global bundle(s) via {method} "
                f"(sha256={receipt['output_sha256'][:12]}, re_fused={re_fused})"
            )
            return receipt
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # -- A/B listening studio ------------------------------------------------

    def _studio_dir(self) -> Path:
        return self.local_store().root / "studio"

    def generate_ab_clips(
        self,
        *,
        caption: str,
        lyrics: str = "[Instrumental]",
        duration: float = 2.0,
        seed: int = 42,
        variants: Sequence[str] = ("base", "global", "personal", "fused"),
        adapter_scale: float = 1.0,
        global_scale: float = 1.0,
        personal_scale: float = 1.0,
    ) -> dict[str, Any]:
        clean_caption = caption.strip()
        if not clean_caption:
            raise ValueError("caption must be non-empty")
        if not (0.2 <= duration <= 600.0):
            raise ValueError("duration must be between 0.2 and 600 seconds")
        if not (0.0 <= adapter_scale <= 2.0):
            raise ValueError("adapter_scale must be between 0.0 and 2.0")
        if not (0.0 <= global_scale <= 2.0):
            raise ValueError("global_scale must be between 0.0 and 2.0")
        if not (0.0 <= personal_scale <= 2.0):
            raise ValueError("personal_scale must be between 0.0 and 2.0")

        req_variants = [v.strip() for v in variants if v.strip()]
        invalid = set(req_variants) - set(eval_mod.VARIANTS.keys())
        if not req_variants or invalid:
            raise ValueError(
                f"invalid variants {sorted(invalid)}; choose from {list(eval_mod.VARIANTS)}"
            )

        with self._lock:
            spec = self.model_spec(with_adapters=True)
            backend = get_backend(spec)
            local = self.store.model(backend.key)

            g_state = local.load_tensors(local.local_global_path)
            p_state = local.load_tensors(local.personal_adapter_path)

            run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
            run_dir = self._studio_dir() / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            exported_dirs: dict[str, Path | None] = {"base": None}
            available_variants: list[str] = []
            skipped: dict[str, str] = {}
            need_export = [v for v in req_variants if v != "base"]
            if need_export:
                if g_state is None or p_state is None:
                    for v in need_export:
                        skipped[v] = (
                            "No trained local adapters yet; "
                            "run a federated or local demo round first."
                        )
                else:
                    assert spec.adapters is not None
                    adapter_stage = run_dir / "_adapters"
                    g_sd, p_sd = StateDict(g_state), StateDict(p_state)
                    for v in need_export:
                        g_s = global_scale if v == "fused" else 1.0
                        p_s = personal_scale if v == "fused" else 1.0
                        exported_dirs[v] = export_fused_adapter(
                            *eval_mod.variant_states(g_sd, p_sd, v),
                            spec.adapters,
                            adapter_stage / v,
                            root=backend.adapter_root,
                            global_scale=g_s,
                            personal_scale=p_s,
                        )

            for v in req_variants:
                if v in exported_dirs:
                    available_variants.append(v)

            gen = backend.open_generator()
            clips: list[dict[str, Any]] = []
            try:
                for v in available_variants:
                    v_dir = run_dir / v
                    paths = gen.generate(
                        exported_dirs[v],
                        caption=clean_caption,
                        seeds=[seed],
                        duration=duration,
                        out_dir=v_dir,
                        lyrics=lyrics,
                        adapter_scale=adapter_scale,
                    )
                    if paths:
                        clip_path = paths[0]
                        clips.append(
                            {
                                "variant": v,
                                "filename": clip_path.name,
                                "audio_url": f"/api/studio/audio/{run_id}/{v}/{clip_path.name}",
                                "size_bytes": clip_path.stat().st_size,
                            }
                        )
            finally:
                gen.close()
                shutil.rmtree(run_dir / "_adapters", ignore_errors=True)
                release_accelerator_memory()

            record = {
                "run_id": run_id,
                "created_at": datetime.now(UTC).isoformat(),
                "model_key": backend.key,
                "personal_profile": local.active_personal_profile(),
                "caption": clean_caption,
                "lyrics": lyrics,
                "duration": duration,
                "seed": seed,
                "adapter_scale": adapter_scale,
                "global_scale": global_scale,
                "personal_scale": personal_scale,
                "clips": clips,
                "skipped": skipped,
            }
            (run_dir / "studio_run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            self._log(
                f"Generated {len(clips)} A/B clip(s) ({', '.join(c['variant'] for c in clips)}) "
                f"for caption={clean_caption!r} (g={global_scale:g}, p={personal_scale:g})"
            )
            return record

    def list_studio_runs(self) -> list[dict[str, Any]]:
        sdir = self._studio_dir()
        if not sdir.is_dir():
            return []
        runs: list[dict[str, Any]] = []
        for meta_path in sorted(sdir.glob("*/studio_run.json"), reverse=True):
            try:
                runs.append(json.loads(meta_path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return runs

    def resolve_audio_path(self, run_id: str, variant: str, filename: str) -> Path:
        r_seg = _safe_segment(run_id, "run_id")
        v_seg = _safe_segment(variant, "variant")
        f_seg = _safe_segment(filename, "filename")
        root = self._studio_dir().resolve()
        target = (root / r_seg / v_seg / f_seg).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise FileNotFoundError(f"audio clip not found: {r_seg}/{v_seg}/{f_seg}")
        return target

    # -- multi-style personal adapter profiles (strictly local) --------------

    def list_profiles(self) -> dict[str, Any]:
        local = self.local_store()
        return {
            "active": local.active_personal_profile(),
            "profiles": local.list_personal_profiles(),
        }

    def save_profile(self, name: str) -> dict[str, Any]:
        with self._lock:
            local = self.local_store()
            local.save_personal_profile(name)
            self._log(f"Saved personal style profile {name!r} (local only)")
            return self.list_profiles()

    def activate_profile(self, name: str) -> dict[str, Any]:
        with self._lock:
            local = self.local_store()
            local.activate_personal_profile(name)
            g_state = local.load_tensors(local.local_global_path)
            p_state = local.load_tensors(local.personal_adapter_path)
            if g_state is not None and p_state is not None:
                spec = self.model_spec(with_adapters=True)
                backend = get_backend(spec)
                assert spec.adapters is not None
                export_fused_adapter(
                    g_state,
                    p_state,
                    spec.adapters,
                    local.fused_adapter_dir,
                    root=backend.adapter_root,
                )
            self._log(
                f"Activated personal style profile {name!r} and refreshed local fused adapter"
            )
            return self.list_profiles()

    def delete_profile(self, name: str) -> dict[str, Any]:
        with self._lock:
            local = self.local_store()
            local.delete_personal_profile(name)
            self._log(f"Deleted personal style profile {name!r}")
            return self.list_profiles()

    # -- zero-CLI local audio library & latent preparation -------------------

    def _library_dir(self, split: str) -> Path:
        if split not in {"train", "eval"}:
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        return self.cfg.client_dir / "library" / split

    def _load_dataset_entries(self, split_dir: Path) -> list[dict[str, Any]]:
        ds_path = split_dir / "dataset.json"
        if not ds_path.is_file():
            return []
        try:
            raw = json.loads(ds_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        samples = raw.get("samples", []) if isinstance(raw, dict) else raw
        return [s for s in samples if isinstance(s, dict)]

    def _save_dataset_entries(self, split_dir: Path, entries: list[dict[str, Any]]) -> Path:
        split_dir.mkdir(parents=True, exist_ok=True)
        ds_path = split_dir / "dataset.json"
        tmp = ds_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"samples": entries}, indent=2) + "\n", encoding="utf-8")
        tmp.replace(ds_path)
        return ds_path

    def list_library(self) -> dict[str, Any]:
        local = self.local_store()
        splits_info: dict[str, Any] = {}
        for split, tdir in (("train", local.tensor_dir), ("eval", local.eval_tensor_dir)):
            sdir = self._library_dir(split)
            entries_by_name = {
                Path(str(e.get("audio_path", ""))).name: e for e in self._load_dataset_entries(sdir)
            }
            tracks: list[dict[str, Any]] = []
            if sdir.is_dir():
                for path in sorted(sdir.iterdir()):
                    if not path.is_file() or path.suffix.lower() not in _AUDIO_EXTS:
                        continue
                    meta = entries_by_name.get(path.name, {})
                    tracks.append(
                        {
                            "filename": path.name,
                            "size_bytes": path.stat().st_size,
                            "caption": str(meta.get("caption", "")),
                            "lyrics": str(meta.get("lyrics", "[Instrumental]")),
                        }
                    )
            tensor_count = len(list(tdir.glob("*.pt"))) if tdir.is_dir() else 0
            splits_info[split] = {
                "library_dir": str(sdir),
                "tracks": tracks,
                "track_count": len(tracks),
                "prepared_tensors": tensor_count,
            }
        return {
            "splits": splits_info,
            "sources": self.store.load_sources(),
        }

    def upload_library_tracks(
        self,
        files: Sequence[tuple[str, bytes]],
        *,
        split: str = "train",
        caption: str = "",
        lyrics: str = "[Instrumental]",
    ) -> dict[str, Any]:
        if not files:
            raise ValueError("select at least one local audio file to add to the library")
        sdir = self._library_dir(split)
        sdir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            entries = self._load_dataset_entries(sdir)
            by_name = {Path(str(e.get("audio_path", ""))).name: e for e in entries}
            added: list[str] = []
            for raw_name, data in files:
                base = Path(raw_name).name
                safe_name = _safe_segment(base, "filename")
                if Path(safe_name).suffix.lower() not in _AUDIO_EXTS:
                    raise ValueError(
                        f"unsupported audio extension for {safe_name!r}; "
                        f"allowed: {', '.join(sorted(_AUDIO_EXTS))}"
                    )
                dest = sdir / safe_name
                dest.write_bytes(data)
                by_name[safe_name] = {
                    "audio_path": str(dest),
                    "filename": safe_name,
                    "caption": caption.strip() or Path(safe_name).stem.replace("_", " "),
                    "lyrics": lyrics.strip() or "[Instrumental]",
                }
                added.append(safe_name)
            ordered = [by_name[k] for k in sorted(by_name)]
            self._save_dataset_entries(sdir, ordered)
            self._log(f"Added {len(added)} local track(s) to {split} library (stays on device)")
            return {"added": added, "library": self.list_library()}

    def update_library_track(
        self, *, split: str, filename: str, caption: str, lyrics: str
    ) -> dict[str, Any]:
        sdir = self._library_dir(split)
        safe_name = _safe_segment(filename, "filename")
        target = sdir / safe_name
        if not target.is_file():
            raise FileNotFoundError(f"track not found in {split} library: {safe_name}")
        with self._lock:
            entries = self._load_dataset_entries(sdir)
            by_name = {Path(str(e.get("audio_path", ""))).name: e for e in entries}
            by_name[safe_name] = {
                "audio_path": str(target),
                "filename": safe_name,
                "caption": caption.strip(),
                "lyrics": lyrics.strip() or "[Instrumental]",
            }
            self._save_dataset_entries(sdir, [by_name[k] for k in sorted(by_name)])
            return self.list_library()

    def delete_library_track(self, *, split: str, filename: str) -> dict[str, Any]:
        sdir = self._library_dir(split)
        safe_name = _safe_segment(filename, "filename")
        target = (sdir / safe_name).resolve()
        if not target.is_relative_to(sdir.resolve()) or not target.is_file():
            raise FileNotFoundError(f"track not found in {split} library: {safe_name}")
        with self._lock:
            target.unlink()
            entries = [
                e
                for e in self._load_dataset_entries(sdir)
                if Path(str(e.get("audio_path", ""))).name != safe_name
            ]
            self._save_dataset_entries(sdir, entries)
            self._log(f"Removed {safe_name} from local {split} library")
            return self.list_library()

    def prepare_library(
        self,
        *,
        split: str = "train",
        audio_dir: str | None = None,
        max_duration: float = 240.0,
    ) -> dict[str, Any]:
        if split not in {"train", "eval"}:
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        if not (1.0 <= max_duration <= 1800.0):
            raise ValueError("max_duration must be between 1 and 1800 seconds")

        with self._lock:
            spec = self.model_spec()
            backend = get_backend(spec)
            local = self.store.model(backend.key)
            out_dir = local.tensor_dir if split == "train" else local.eval_tensor_dir

            if audio_dir and audio_dir.strip():
                src_dir = Path(audio_dir).expanduser().resolve()
                if not src_dir.is_dir():
                    raise FileNotFoundError(f"audio folder not found: {src_dir}")
                ds_json = src_dir / "dataset.json"
                ds_arg = ds_json if ds_json.is_file() else None
            else:
                src_dir = self._library_dir(split)
                ds_json = src_dir / "dataset.json"
                ds_arg = ds_json if ds_json.is_file() else None
                if not src_dir.is_dir():
                    raise FileNotFoundError(
                        f"no tracks in local {split} library yet; upload audio or specify a folder"
                    )

            result = backend.prepare(
                audio_dir=src_dir,
                dataset_json=ds_arg,
                out_dir=out_dir,
                max_duration=max_duration,
            )
            if result.processed == 0:
                raise ValueError(f"no supported audio files found in {src_dir}")
            self.store.record_source(split, src_dir)
            self._log(f"Prepared {result.processed}/{result.total} {split} track(s) into {out_dir}")
            return {
                "split": split,
                "processed": result.processed,
                "total": result.total,
                "out_dir": str(out_dir),
                "library": self.list_library(),
                "overview": self.overview(),
            }
