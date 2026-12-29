"""Validate a local environment before running fedlora-music.

Checks Python version, core and optional packages, hardware acceleration,
required CLI tools, disk space, and (optionally) a client directory,
ACE-Step model root, or node config TOML.

    fedlora-doctor
    fedlora-doctor --model-root ../ACE-Step-1.5 --node-config node_config.toml
    fedlora-doctor --json
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from fedlora_music.config import LocalPolicy

Status = Literal["ok", "warn", "fail"]

_REQUIRED_PACKAGES = ("torch", "flwr", "peft", "safetensors", "cryptography")
_OPTIONAL_PACKAGES = ("soundfile", "transformers", "toga", "pytest", "ruff")
_TOOLS = ("git", "uv", "flwr")
_OPTIONAL_TOOLS = ("docker", "limactl")
_MIN_FREE_GB_TOY = 1.0
_MIN_FREE_GB_ACESTEP = 15.0


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str
    required: bool = True


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_python() -> CheckResult:
    major, minor, micro = sys.version_info[:3]
    ver = f"{major}.{minor}.{micro}"
    if (major, minor) in {(3, 11), (3, 12)}:
        return CheckResult("python", "ok", f"{ver} ({platform.system()} {platform.machine()})")
    return CheckResult(
        "python",
        "fail",
        f"{ver} is outside the supported range >=3.11,<3.13 (required by ACE-Step)",
    )


def check_packages() -> list[CheckResult]:
    results: list[CheckResult] = []
    for pkg in _REQUIRED_PACKAGES:
        ver = _pkg_version(pkg)
        if ver is not None:
            results.append(CheckResult(f"package:{pkg}", "ok", ver))
        else:
            results.append(CheckResult(f"package:{pkg}", "fail", "not installed"))
    for pkg in _OPTIONAL_PACKAGES:
        ver = _pkg_version(pkg)
        if ver is not None:
            results.append(CheckResult(f"package:{pkg}", "ok", ver, required=False))
        else:
            results.append(
                CheckResult(f"package:{pkg}", "warn", "not installed (optional)", required=False)
            )
    return results


def check_hardware() -> CheckResult:
    try:
        import torch
    except ImportError:
        return CheckResult("hardware", "warn", "torch not installed; cannot probe GPU", False)

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        bf16 = "bf16" if torch.cuda.is_bf16_supported() else "fp32"
        return CheckResult("hardware", "ok", f"CUDA ({name}, {bf16})", required=False)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return CheckResult("hardware", "ok", "Apple Silicon MPS", required=False)
    return CheckResult(
        "hardware",
        "warn",
        "CPU only (fine for toy backend and generation; GPU/MPS recommended for ACE-Step)",
        required=False,
    )


def _which(tool: str) -> str | None:
    venv_bin = Path(sys.executable).parent / tool
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    return shutil.which(tool)


def check_tools() -> list[CheckResult]:
    results: list[CheckResult] = []
    for tool in _TOOLS:
        found = _which(tool)
        if found:
            results.append(CheckResult(f"tool:{tool}", "ok", found, required=(tool == "flwr")))
        else:
            status: Status = "fail" if tool == "flwr" else "warn"
            results.append(
                CheckResult(f"tool:{tool}", status, "not found on PATH", required=(tool == "flwr"))
            )
    for tool in _OPTIONAL_TOOLS:
        found = _which(tool)
        detail = found or "not found (only needed for sandbox/VM workflows)"
        results.append(
            CheckResult(f"tool:{tool}", "ok" if found else "warn", detail, required=False)
        )
    return results


def check_disk(target: Path, min_gb: float) -> CheckResult:
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024**3)
    if free_gb >= min_gb:
        return CheckResult(
            "disk",
            "ok",
            f"{free_gb:.1f} GiB free at {probe} (recommended >= {min_gb:.0f} GiB)",
            required=False,
        )
    return CheckResult(
        "disk",
        "warn",
        f"{free_gb:.1f} GiB free at {probe} (recommended >= {min_gb:.0f} GiB)",
        required=False,
    )


def check_model_root(model_root: Path, variant: str = "acestep-v15-turbo") -> CheckResult:
    root = model_root.expanduser().resolve()
    ckpt = root / "checkpoints" / variant
    if not root.is_dir():
        return CheckResult("model-root", "fail", f"directory does not exist: {root}")
    if not ckpt.is_dir():
        return CheckResult(
            "model-root",
            "fail",
            f"missing checkpoints directory {ckpt} (run `uv run acestep-download` in {root})",
        )
    return CheckResult("model-root", "ok", f"found checkpoints at {ckpt}")


def check_client_dir(client_dir: Path) -> CheckResult:
    root = client_dir.expanduser().resolve()
    if not root.exists():
        return CheckResult(
            "client-dir",
            "warn",
            f"{root} does not exist yet (will be created by fedlora-prepare)",
            required=False,
        )
    if not root.is_dir():
        return CheckResult("client-dir", "fail", f"{root} exists but is not a directory")
    writable = os.access(root, os.W_OK)
    if not writable:
        return CheckResult("client-dir", "fail", f"{root} is not writable")
    return CheckResult("client-dir", "ok", f"writable directory: {root}")


def check_node_config(path: Path) -> CheckResult:
    cfg_path = path.expanduser().resolve()
    if not cfg_path.is_file():
        return CheckResult("node-config", "fail", f"file not found: {cfg_path}")
    try:
        raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        policy = LocalPolicy.from_node_config(raw)
    except Exception as exc:
        return CheckResult("node-config", "fail", f"invalid node config {cfg_path}: {exc}")
    allowed = ", ".join(sorted(policy.allowed_backends)) or "none"
    return CheckResult(
        "node-config",
        "ok",
        f"valid TOML (allowed-backends={allowed}, epsilon-budget={policy.epsilon_budget})",
    )


def run_checks(
    *,
    model_root: Path | None = None,
    model_variant: str = "acestep-v15-turbo",
    client_dir: Path | None = None,
    node_config: Path | None = None,
) -> list[CheckResult]:
    results: list[CheckResult] = [check_python()]
    results.extend(check_packages())
    results.append(check_hardware())
    results.extend(check_tools())
    disk_target = client_dir or model_root or Path.cwd()
    min_gb = _MIN_FREE_GB_ACESTEP if model_root is not None else _MIN_FREE_GB_TOY
    results.append(check_disk(disk_target, min_gb))
    if model_root is not None:
        results.append(check_model_root(model_root, model_variant))
    if client_dir is not None:
        results.append(check_client_dir(client_dir))
        key_path = client_dir.expanduser().resolve() / "keys" / "supernode_key"
        if key_path.is_file():
            from fedlora_music.security import check_private_key_permissions

            try:
                check_private_key_permissions(key_path)
            except PermissionError as exc:
                results.append(CheckResult("identity-key", "fail", str(exc)))
            else:
                results.append(
                    CheckResult("identity-key", "ok", f"restricted permissions: {key_path}")
                )
    if node_config is not None:
        results.append(check_node_config(node_config))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model-root",
        type=Path,
        default=None,
        help="Optional ACE-Step checkout to verify checkpoints under <root>/checkpoints/",
    )
    ap.add_argument(
        "--model-variant",
        default="acestep-v15-turbo",
        help="Model variant folder expected under <model-root>/checkpoints/",
    )
    ap.add_argument(
        "--client-dir",
        type=Path,
        default=None,
        help="Optional client data directory to verify existence and write permissions",
    )
    ap.add_argument(
        "--node-config",
        type=Path,
        default=None,
        help="Optional Flower node_config.toml to parse and validate",
    )
    ap.add_argument("--json", action="store_true", help="Emit results as JSON")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on warnings as well as failures",
    )
    args = ap.parse_args(argv)

    results = run_checks(
        model_root=args.model_root,
        model_variant=args.model_variant,
        client_dir=args.client_dir,
        node_config=args.node_config,
    )
    failed = any(r.status == "fail" for r in results)
    warned = any(r.status == "warn" for r in results)

    if args.json:
        print(
            json.dumps(
                {
                    "ok": not failed and (not args.strict or not warned),
                    "checks": [asdict(r) for r in results],
                },
                indent=2,
            )
        )
    else:
        for r in results:
            tag = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}[r.status]
            print(f"[{tag}] {r.name:<22} {r.detail}")
        summary = "FAIL" if failed else ("WARN" if warned else "OK")
        print(f"\nEnvironment check: {summary}")

    if failed or (args.strict and warned):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
