"""Reproducibility metadata: dataset checksums, preprocessing params, seeds, and code revision."""

from __future__ import annotations

import hashlib
import importlib.metadata
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROVENANCE_SCHEMA_VERSION = 1


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file's bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_checksum(entries: Sequence[tuple[str, Path]]) -> str:
    """Deterministic SHA-256 over ``(logical_key, file_path)`` pairs.

    Order-independent with respect to input ordering (sorted by ``logical_key``) and
    independent of absolute mount paths.
    """
    h = hashlib.sha256()
    for key, path in sorted(entries, key=lambda item: item[0]):
        digest = file_sha256(path)
        h.update(f"{key}\0{digest}\n".encode())
    return h.hexdigest()


def package_version(name: str = "fedlora-music") -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0+unknown"


def git_revision(repo_dir: Path | None = None) -> str | None:
    """Return the short git commit SHA (with ``-dirty`` if modified), or ``None``."""
    cwd = str(repo_dir) if repo_dir is not None else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return None


def build_provenance(
    *,
    dataset: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    seeds: Mapping[str, int | None],
    model: Mapping[str, Any] | None = None,
    repo_dir: Path | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Assemble a machine-readable provenance manifest."""
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "package_version": package_version(),
        "git_revision": git_revision(repo_dir),
        "created_at": created_at or datetime.now(UTC).isoformat(),
        "dataset": dict(dataset),
        "preprocessing": dict(preprocessing),
        "seeds": dict(seeds),
        **({"model": dict(model)} if model is not None else {}),
    }
