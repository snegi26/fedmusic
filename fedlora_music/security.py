"""Security helpers for credentials, model-weight integrity, and safe archive extraction."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tarfile
from collections.abc import Iterable
from pathlib import Path

from fedlora_music.reproducibility import file_sha256

CHECKSUM_FILE = "SHA256SUMS.json"

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)


def check_private_key_permissions(path: Path) -> None:
    """Verify a private key file exists and is not readable by group or others on POSIX."""
    if not path.is_file():
        raise FileNotFoundError(f"private key not found: {path}")
    if os.name != "posix":
        return
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(
            f"private key {path} has overly permissive mode {oct(mode)}; "
            f"restrict it with `chmod 600 {path}`"
        )


def verify_file_sha256(path: Path, expected_sha256: str) -> None:
    """Raise ``ValueError`` if ``path`` does not match ``expected_sha256``."""
    actual = file_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"checksum mismatch for {path.name}: expected {expected_sha256}, got {actual}"
        )


def compute_directory_checksums(
    directory: Path, *, exclude: Iterable[str] = (CHECKSUM_FILE,)
) -> dict[str, str]:
    """Return ``{relative_posix_path: sha256}`` for every regular file under ``directory``."""
    skip = set(exclude)
    out: dict[str, str] = {}
    for p in sorted(directory.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(directory).as_posix()
        if rel in skip:
            continue
        out[rel] = file_sha256(p)
    return out


def write_checksum_manifest(directory: Path) -> Path:
    """Write ``SHA256SUMS.json`` covering all files in ``directory``."""
    sums = compute_directory_checksums(directory)
    manifest = directory / CHECKSUM_FILE
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps({"algorithm": "sha256", "files": sums}, indent=2), encoding="utf-8")
    tmp.replace(manifest)
    return manifest


def verify_checksum_manifest(directory: Path) -> dict[str, str]:
    """Verify every file recorded in ``directory / SHA256SUMS.json``."""
    manifest = directory / CHECKSUM_FILE
    if not manifest.is_file():
        raise FileNotFoundError(f"missing checksum manifest: {manifest}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    files = data.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"invalid checksum manifest format in {manifest}")
    for rel, expected in files.items():
        target = (directory / rel).resolve()
        if not target.is_relative_to(directory.resolve()):
            raise ValueError(f"unsafe path in checksum manifest: {rel!r}")
        if not target.is_file():
            raise FileNotFoundError(f"missing file listed in checksum manifest: {rel}")
        verify_file_sha256(target, str(expected))
    return {str(k): str(v) for k, v in files.items()}


def safe_extract_tar(archive: Path, dest: Path) -> list[Path]:
    """Extract only regular files and directories from a tar archive inside ``dest``.

    Rejects path traversal (``..``), absolute paths, symlinks, hardlinks, and special
    device files so untrusted archives cannot write outside ``dest``.
    """
    dest_resolved = dest.expanduser().resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(archive, "r:*") as tf:
        members = tf.getmembers()
        for member in members:
            name = member.name
            if name.startswith("/") or name.startswith("\\"):
                raise ValueError(f"archive member has absolute path: {name!r}")
            if ".." in Path(name).parts:
                raise ValueError(f"archive member escapes destination: {name!r}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(
                    f"archive member {name!r} has unsupported type (links/devices are disallowed)"
                )
            target = (dest_resolved / name).resolve()
            if target != dest_resolved and not target.is_relative_to(dest_resolved):
                raise ValueError(f"archive member escapes destination: {name!r}")

        for member in members:
            target = (dest_resolved / member.name).resolve()
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            tmp = target.with_name(f".{target.name}.tmp")
            with src, tmp.open("wb") as out_fh:
                while chunk := src.read(1 << 20):
                    out_fh.write(chunk)
            tmp.replace(target)
            extracted.append(target)
    return extracted


def redact_secrets(text: str) -> str:
    """Replace PEM private key blocks in text before logging."""
    return _PEM_BLOCK_RE.sub("[REDACTED PRIVATE KEY]", text)


def stable_digest(parts: Iterable[str]) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()
