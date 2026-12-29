"""Export and import versioned, checksum-verified adapter and experiment bundles.

Adapters:
    fedlora-export adapter --server-output-dir server_out --out global_bundle.tar.gz
    fedlora-export adapter --client-dir clients/client-0 --kind fused \\
        --include-private --out fused.tar.gz
    fedlora-import adapter --bundle global_bundle.tar.gz --dest restored/

Experiments (excludes raw audio, private keys, and adapter weights):
    fedlora-export experiment --exp-dir ../fedlora-exp/synthetic-eras --out exp_bundle.tar.gz
    fedlora-import experiment --bundle exp_bundle.tar.gz --dest imported-exp/
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tarfile
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fedlora_music.backends import backend_class
from fedlora_music.cli import add_model_args, model_spec
from fedlora_music.reproducibility import file_sha256, package_version
from fedlora_music.security import safe_extract_tar, verify_file_sha256
from fedlora_music.store import ClientStore

BUNDLE_SCHEMA_VERSION = 1
ADAPTER_KINDS = ("global", "personal", "fused")
PRIVATE_ADAPTER_KINDS = frozenset({"personal", "fused"})

# Only portable, non-sensitive summary/manifest/plot files belong in an experiment bundle.
_EXPERIMENT_FILENAMES = frozenset(
    {
        "partition.json",
        "results.csv",
        "results.json",
        "summary.json",
        "era_features.csv",
        "report.md",
        "results.md",
        "run_config.toml",
        "server_state.json",
    }
)


def _write_tar_gz(
    out_path: Path, manifest: dict[str, Any], files: Iterable[tuple[str, Path]]
) -> Path:
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))
        for arcname, src in sorted(files, key=lambda item: item[0]):
            tf.add(src, arcname=arcname, recursive=False)
    tmp.replace(out_path)
    return out_path


def export_adapter(
    *,
    kind: str,
    out_path: Path,
    client_dir: Path | None = None,
    server_output_dir: Path | None = None,
    model_key: str = "acestep/acestep-v15-turbo",
    model_fingerprint: str | None = None,
    include_private: bool = False,
) -> Path:
    """Package a trained adapter with a SHA-256 manifest into a ``.tar.gz`` archive."""
    if kind not in ADAPTER_KINDS:
        raise ValueError(f"adapter kind must be one of {ADAPTER_KINDS}, got {kind!r}")
    if kind in PRIVATE_ADAPTER_KINDS and not include_private:
        raise PermissionError(
            f"refusing to export private {kind!r} adapter without --include-private; "
            "personal and fused adapters can memorize local training audio"
        )

    files: list[tuple[str, Path]] = []
    if kind == "global" and server_output_dir is not None:
        src = server_output_dir.expanduser().resolve() / "global_adapter.safetensors"
        if not src.is_file():
            raise FileNotFoundError(f"global adapter not found at {src}")
        files.append(("payload/global_adapter.safetensors", src))
    else:
        if client_dir is None:
            raise ValueError(f"exporting {kind!r} adapter requires --client-dir")
        local = ClientStore(client_dir.expanduser().resolve()).model(model_key)
        if kind == "global":
            src = local.local_global_path
            if not src.is_file():
                raise FileNotFoundError(f"local global adapter not found at {src}")
            files.append(("payload/global_adapter_local.safetensors", src))
        elif kind == "personal":
            src = local.personal_adapter_path
            if not src.is_file():
                raise FileNotFoundError(f"personal adapter not found at {src}")
            files.append(("payload/personal_adapter.safetensors", src))
        else:
            fused_dir = local.fused_adapter_dir
            if not fused_dir.is_dir():
                raise FileNotFoundError(f"fused adapter directory not found at {fused_dir}")
            for p in sorted(fused_dir.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(fused_dir).as_posix()
                    files.append((f"payload/fused_adapter/{rel}", p))
            if not files:
                raise FileNotFoundError(f"fused adapter directory is empty: {fused_dir}")

    checksums = {arc: file_sha256(src) for arc, src in files}
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_type": "adapter",
        "package_version": package_version(),
        "created_at": datetime.now(UTC).isoformat(),
        "adapter_kind": kind,
        "contains_private_weights": kind in PRIVATE_ADAPTER_KINDS,
        "model_key": model_key,
        "model_fingerprint": model_fingerprint,
        "files": checksums,
    }
    return _write_tar_gz(out_path, manifest, files)


def _extract_and_verify(bundle: Path, expected_type: str) -> tuple[Path, dict[str, Any]]:
    stage = Path(tempfile.mkdtemp(prefix="fedlora-import-"))
    try:
        safe_extract_tar(bundle, stage)
        manifest_path = stage / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"bundle {bundle} is missing manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("bundle_type") != expected_type:
            raise ValueError(
                f"expected bundle_type={expected_type!r}, got {manifest.get('bundle_type')!r}"
            )
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("bundle manifest lists no files")
        for rel, expected_sha in files.items():
            target = (stage / rel).resolve()
            if not target.is_relative_to(stage.resolve()) or not target.is_file():
                raise FileNotFoundError(f"bundle is missing declared file {rel!r}")
            verify_file_sha256(target, str(expected_sha))
        return stage, manifest
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def import_adapter(
    *,
    bundle: Path,
    dest: Path,
    expected_model_key: str | None = None,
    expected_fingerprint: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Verify and import an adapter bundle into ``dest``."""
    stage, manifest = _extract_and_verify(bundle.expanduser().resolve(), "adapter")
    try:
        if (
            not force
            and expected_model_key is not None
            and manifest.get("model_key") != expected_model_key
        ):
            raise ValueError(
                f"adapter bundle is for model {manifest.get('model_key')!r}, "
                f"expected {expected_model_key!r} (pass --force to override)"
            )
        if (
            not force
            and expected_fingerprint is not None
            and manifest.get("model_fingerprint")
            and manifest.get("model_fingerprint") != expected_fingerprint
        ):
            raise ValueError(
                "adapter bundle base-weight fingerprint does not match the local model "
                "(pass --force to override)"
            )

        dest_dir = dest.expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        payload_root = stage / "payload"
        for src in sorted(payload_root.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(payload_root)
            out = dest_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
        shutil.copy2(stage / "manifest.json", dest_dir / "manifest.json")
        return manifest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def export_experiment(*, exp_dir: Path, out_path: Path) -> Path:
    """Package portable experiment summaries, provenance, and plots (no audio or keys)."""
    root = exp_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"experiment directory not found: {root}")
    files: list[tuple[str, Path]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        # Skip raw audio, tensors, keys, and adapter weights.
        if any(part in {"audio", "tensors", "keys", "state", "export"} for part in rel.parts):
            continue
        if p.name in _EXPERIMENT_FILENAMES or (p.suffix.lower() == ".svg" and "plots" in rel.parts):
            files.append((f"payload/{rel.as_posix()}", p))
    if not files:
        raise FileNotFoundError(
            f"no exportable experiment manifests/reports/plots found under {root}"
        )

    checksums = {arc: file_sha256(src) for arc, src in files}
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_type": "experiment",
        "experiment_name": root.name,
        "package_version": package_version(),
        "created_at": datetime.now(UTC).isoformat(),
        "files": checksums,
    }
    return _write_tar_gz(out_path, manifest, files)


def import_experiment(*, bundle: Path, dest: Path) -> dict[str, Any]:
    """Verify and import an experiment bundle into ``dest``."""
    stage, manifest = _extract_and_verify(bundle.expanduser().resolve(), "experiment")
    try:
        dest_dir = dest.expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        payload_root = stage / "payload"
        for src in sorted(payload_root.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(payload_root)
            out = dest_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
        shutil.copy2(stage / "manifest.json", dest_dir / "manifest.json")
        return manifest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# -- CLIs ----------------------------------------------------------------------------


def main_export(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export checksum-verified adapter or experiment bundles."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    ad = sub.add_parser("adapter", help="export a trained adapter bundle (.tar.gz)")
    ad.add_argument("--kind", choices=ADAPTER_KINDS, default="global")
    ad.add_argument("--client-dir", type=Path, default=None)
    ad.add_argument("--server-output-dir", type=Path, default=None)
    add_model_args(ad)
    ad.add_argument(
        "--include-private",
        action="store_true",
        help="Required to export personal or fused adapters (may memorize local audio)",
    )
    ad.add_argument("--out", type=Path, required=True, help="Output .tar.gz path")

    ex = sub.add_parser(
        "experiment", help="export an experiment report/provenance bundle (.tar.gz)"
    )
    ex.add_argument("--exp-dir", type=Path, required=True)
    ex.add_argument("--out", type=Path, required=True, help="Output .tar.gz path")

    args = ap.parse_args(argv)
    if args.cmd == "adapter":
        spec = model_spec(args)
        backend = backend_class(spec.backend)(spec)
        try:
            fp: str | None = backend.fingerprint()
        except (FileNotFoundError, ValueError):
            fp = None
        out = export_adapter(
            kind=args.kind,
            out_path=args.out,
            client_dir=args.client_dir,
            server_output_dir=args.server_output_dir,
            model_key=backend.key,
            model_fingerprint=fp,
            include_private=args.include_private,
        )
        print(out)
        return 0

    out = export_experiment(exp_dir=args.exp_dir, out_path=args.out)
    print(out)
    return 0


def main_import(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify and import adapter or experiment bundles.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ad = sub.add_parser("adapter", help="verify and import an adapter bundle (.tar.gz)")
    ad.add_argument("--bundle", type=Path, required=True)
    ad.add_argument("--dest", type=Path, required=True)
    add_model_args(ad)
    ad.add_argument(
        "--force", action="store_true", help="Skip model key and base-weight fingerprint checks"
    )

    ex = sub.add_parser("experiment", help="verify and import an experiment bundle (.tar.gz)")
    ex.add_argument("--bundle", type=Path, required=True)
    ex.add_argument("--dest", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "adapter":
        expected_key: str | None = None
        expected_fp: str | None = None
        if args.model_backend or args.model_variant or args.model_root:
            spec = model_spec(args)
            backend = backend_class(spec.backend)(spec)
            expected_key = backend.key
            try:
                expected_fp = backend.fingerprint()
            except (FileNotFoundError, ValueError):
                expected_fp = None
        manifest = import_adapter(
            bundle=args.bundle,
            dest=args.dest,
            expected_model_key=expected_key,
            expected_fingerprint=expected_fp,
            force=args.force,
        )
        print(
            f"Imported {manifest['adapter_kind']} adapter ({manifest['model_key']}) -> "
            f"{args.dest.expanduser().resolve()}"
        )
        return 0

    manifest = import_experiment(bundle=args.bundle, dest=args.dest)
    print(
        f"Imported experiment {manifest['experiment_name']} ({len(manifest['files'])} files) -> "
        f"{args.dest.expanduser().resolve()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main_export())
