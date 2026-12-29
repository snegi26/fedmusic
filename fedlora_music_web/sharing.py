"""Style-safe DP weight sharing and peer-to-peer uniform FedAvg merge.

Privacy invariant:
    Only ``global`` adapter tensors (shared musical prior) may ever be exported,
    verified, or merged. Personal adapters, fused adapters, raw audio, latents,
    and sample counts are strictly blocked at this layer.

Two safe sharing workflows:
    1. ``source="server"`` — package an already DP-aggregated ``global_adapter.safetensors``
       from ``server_output_dir`` (0 additional ε spent).
    2. ``source="client_dp"`` — clip and add calibrated Gaussian DP noise
       ``N(0, (sigma * C)^2)`` to trainable ``global`` LoRA-B coordinates before writing
       the bundle, enforcing ``LocalPolicy`` and recording the release in
       ``privacy_ledger.json``.
"""

from __future__ import annotations

import io
import json
import shutil
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from fedlora_music.adapters import GLOBAL, PERSONAL, is_param_of
from fedlora_music.config import LocalPolicy, PrivacySpec
from fedlora_music.privacy import PrivacyLedger, privatize_update
from fedlora_music.reproducibility import file_sha256, package_version
from fedlora_music.security import safe_extract_tar, verify_file_sha256
from fedlora_music.store import ClientStore, ModelStore

SAFE_BUNDLE_TYPE = "safe_global_share"
ACCEPTED_BUNDLE_TYPES = frozenset({SAFE_BUNDLE_TYPE, "adapter"})
BUNDLE_SCHEMA_VERSION = 1


class StyleLeakageError(PermissionError):
    """Raised when an export or import attempts to include personal/style weights."""


class BudgetRefusedError(PermissionError):
    """Raised when a DP-sanitized share would exceed the client's epsilon budget."""


def audit_global_state_dict(state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Verify that ``state`` contains exclusively finite ``global`` adapter tensors."""
    if not state:
        raise StyleLeakageError("adapter state is empty; nothing safe to share")
    frozen_a = 0
    trainable_b = 0
    other_global = 0
    total_params = 0
    for key, tensor in state.items():
        if is_param_of(key, PERSONAL) or ".personal." in key:
            raise StyleLeakageError(
                f"blocked style leakage: tensor {key!r} belongs to the private personal adapter"
            )
        if not is_param_of(key, GLOBAL):
            raise StyleLeakageError(
                f"blocked non-global tensor {key!r}; only global adapter weights may be shared"
            )
        if not tensor.is_floating_point():
            raise ValueError(f"global tensor {key!r} must be floating-point, got {tensor.dtype}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"global tensor {key!r} contains NaN or Inf values")
        total_params += tensor.numel()
        if ".lora_A." in key:
            frozen_a += 1
        elif ".lora_B." in key:
            trainable_b += 1
        else:
            other_global += 1
    return {
        "passed": True,
        "contains_personal_weights": False,
        "global_tensor_count": len(state),
        "frozen_a_tensors": frozen_a,
        "trainable_b_tensors": trainable_b,
        "other_global_tensors": other_global,
        "total_parameters": total_params,
    }


def latest_copy_check(local: ModelStore) -> dict[str, Any] | None:
    """Read the most recent local copy-screening result from ``eval/runs/*/report.json``."""
    runs_dir = local.eval_dir / "runs"
    if not runs_dir.is_dir():
        return None
    reports = sorted(runs_dir.glob("*/report.json"), reverse=True)
    for report_path in reports:
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        variants = payload.get("variants")
        if not isinstance(variants, dict):
            continue
        for variant_name in ("global", "fused"):
            copy_info = variants.get(variant_name, {}).get("copy")
            if isinstance(copy_info, dict):
                return {
                    "variant": variant_name,
                    "report": report_path.parent.name,
                    **copy_info,
                }
    return None


def _write_bundle(out_path: Path, manifest: dict[str, Any], adapter_file: Path) -> Path:
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))
        tf.add(adapter_file, arcname="payload/global_adapter.safetensors", recursive=False)
    tmp.replace(out_path)
    return out_path


def preview_dp_share(
    *,
    client_dir: Path,
    model_key: str,
    source: str,
    privacy: PrivacySpec,
    policy: LocalPolicy,
    server_output_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute privacy budget impact, source availability, and copy-check status before sharing."""
    if source not in {"client_dp", "server"}:
        raise ValueError(f"share source must be 'client_dp' or 'server', got {source!r}")

    effective = policy.effective_privacy(privacy)
    store = ClientStore(client_dir.expanduser().resolve())
    local = store.model(model_key)
    ledger = PrivacyLedger.load(store.ledger_path)
    eps_before = ledger.epsilon(effective.delta)

    if source == "server":
        src_path = (
            server_output_dir.expanduser().resolve() / "global_adapter.safetensors"
            if server_output_dir is not None
            else None
        )
        eps_after = eps_before
        allowed = bool(src_path and src_path.is_file())
        reason = None if allowed else f"No server global adapter found at {src_path}"
    else:
        src_path = local.local_global_path
        eps_after = ledger.epsilon(effective.delta, extra=effective.noise_multiplier)
        if not src_path.is_file():
            allowed = False
            reason = (
                f"No trained global adapter at {src_path}. "
                "Complete at least one federated or local demo round first."
            )
        elif eps_after > effective.epsilon_budget:
            allowed = False
            reason = (
                f"Sharing would spend ε={eps_after:.2f}, exceeding client budget "
                f"ε≤{effective.epsilon_budget:.2f}. Raise σ or stop sharing."
            )
        else:
            allowed = True
            reason = None

    return {
        "source": source,
        "allowed": allowed,
        "reason": reason,
        "source_path": str(src_path) if src_path else None,
        "source_exists": bool(src_path and src_path.is_file()),
        "effective_privacy": {
            "clip_norm": effective.clip_norm,
            "noise_multiplier": effective.noise_multiplier,
            "delta": effective.delta,
            "epsilon_budget": effective.epsilon_budget,
        },
        "ledger": {
            "releases_so_far": ledger.releases,
            "epsilon_before": eps_before,
            "epsilon_after": eps_after,
            "epsilon_cost": max(0.0, eps_after - eps_before),
            "budget_remaining_after": max(0.0, effective.epsilon_budget - eps_after),
        },
        "style_isolation": {
            "personal_adapter_shared": False,
            "fused_adapter_shared": False,
            "raw_audio_shared": False,
            "sample_counts_shared": False,
            "only_global_lora_b_noised": source == "client_dp",
        },
        "copy_check": latest_copy_check(local),
    }


def export_safe_global_bundle(
    *,
    client_dir: Path,
    model_key: str,
    model_fingerprint: str | None,
    source: str,
    privacy: PrivacySpec,
    policy: LocalPolicy,
    out_path: Path,
    server_output_dir: Path | None = None,
    adapter_kind: str = "global",
    generator: torch.Generator | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Export a style-safe, DP-sanitized global adapter ``.tar.gz`` bundle with receipt."""
    if adapter_kind != "global":
        raise StyleLeakageError(
            f"blocked: {adapter_kind!r} adapters contain local style and cannot be shared "
            "via safe weight sharing; only DP-sanitized 'global' weights are allowed"
        )
    if source not in {"client_dp", "server"}:
        raise ValueError(f"share source must be 'client_dp' or 'server', got {source!r}")

    effective = policy.effective_privacy(privacy)
    store = ClientStore(client_dir.expanduser().resolve())
    local = store.model(model_key)
    ledger = PrivacyLedger.load(store.ledger_path)
    eps_before = ledger.epsilon(effective.delta)
    copy_info = latest_copy_check(local)

    stage = Path(tempfile.mkdtemp(prefix="fedlora-share-"))
    try:
        sanitized_path = stage / "global_adapter.safetensors"
        if source == "server":
            if server_output_dir is None:
                raise ValueError("server_output_dir is required when source='server'")
            src_file = server_output_dir.expanduser().resolve() / "global_adapter.safetensors"
            if not src_file.is_file():
                raise FileNotFoundError(f"server global adapter not found at {src_file}")
            raw_state = load_file(str(src_file))
            audit = audit_global_state_dict(raw_state)
            save_file({k: v.contiguous() for k, v in raw_state.items()}, str(sanitized_path))
            receipt: dict[str, Any] = {
                "mechanism": "server_dp_aggregated",
                "additional_epsilon_spent": 0.0,
                "epsilon_before": eps_before,
                "epsilon_after": eps_before,
                "epsilon_budget": effective.epsilon_budget,
                "noise_multiplier": None,
                "clip_norm": None,
                "delta": effective.delta,
                "pre_clip_norm": None,
            }
        else:
            eps_after = ledger.epsilon(effective.delta, extra=effective.noise_multiplier)
            if eps_after > effective.epsilon_budget:
                raise BudgetRefusedError(
                    f"privacy budget exhausted: sharing would reach ε={eps_after:.2f} "
                    f"(budget ε≤{effective.epsilon_budget:.2f})"
                )
            src_file = local.local_global_path
            if not src_file.is_file():
                raise FileNotFoundError(f"local global adapter not found at {src_file}")
            raw_state = load_file(str(src_file))
            audit = audit_global_state_dict(raw_state)

            # Under FFA-LoRA, shared A is public/frozen; privatize trainable B coordinates.
            b_keys = [k for k in raw_state if ".lora_B." in k]
            if not b_keys:
                b_keys = list(raw_state.keys())
            b_subset = {k: raw_state[k] for k in b_keys}
            noised_b, pre_clip_norm = privatize_update(
                b_subset,
                effective.clip_norm,
                effective.noise_multiplier,
                generator=generator,
            )
            sanitized = {
                k: (noised_b[k] if k in noised_b else raw_state[k]).contiguous() for k in raw_state
            }
            audit = audit_global_state_dict(sanitized)
            save_file(sanitized, str(sanitized_path))

            # Persist the DP release in the client's ledger so repeated shares cannot bypass ε.
            ledger.record(effective.noise_multiplier)
            ledger.save(store.ledger_path)
            receipt = {
                "mechanism": "client_gaussian_dp_ffa_lora",
                "additional_epsilon_spent": max(0.0, eps_after - eps_before),
                "epsilon_before": eps_before,
                "epsilon_after": eps_after,
                "epsilon_budget": effective.epsilon_budget,
                "noise_multiplier": effective.noise_multiplier,
                "clip_norm": effective.clip_norm,
                "delta": effective.delta,
                "pre_clip_norm": pre_clip_norm,
                "ledger_releases": ledger.releases,
            }

        adapter_sha = file_sha256(sanitized_path)
        manifest = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "bundle_type": SAFE_BUNDLE_TYPE,
            "adapter_kind": "global",
            "contains_private_weights": False,
            "package_version": package_version(),
            "created_at": datetime.now(UTC).isoformat(),
            "model_key": model_key,
            "model_fingerprint": model_fingerprint,
            "style_leakage_audit": audit,
            "privacy_receipt": receipt,
            "copy_check": copy_info,
            "files": {"payload/global_adapter.safetensors": adapter_sha},
        }
        bundle_path = _write_bundle(out_path, manifest, sanitized_path)
        manifest["bundle_sha256"] = file_sha256(bundle_path)
        manifest["bundle_filename"] = bundle_path.name
        return bundle_path, manifest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def verify_global_bundle(
    *,
    bundle_path: Path,
    expected_model_key: str | None = None,
    expected_fingerprint: str | None = None,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Verify archive safety, SHA-256 checksums, zero personal weights, and model compatibility."""
    bundle = bundle_path.expanduser().resolve()
    stage = Path(tempfile.mkdtemp(prefix="fedlora-verify-"))
    try:
        safe_extract_tar(bundle, stage)
        manifest_path = stage / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError("bundle is missing manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        btype = manifest.get("bundle_type")
        if btype not in ACCEPTED_BUNDLE_TYPES:
            raise ValueError(f"unsupported bundle_type {btype!r}; expected safe global adapter")
        if manifest.get("contains_private_weights") is not False:
            raise StyleLeakageError(
                "rejected bundle: contains_private_weights is not false; "
                "refusing to import personal or fused style weights"
            )
        if manifest.get("adapter_kind") != "global":
            raise StyleLeakageError(
                f"rejected bundle: adapter_kind={manifest.get('adapter_kind')!r} "
                "(only 'global' allowed)"
            )

        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("bundle manifest lists no files")
        safetensors_files: list[Path] = []
        for rel, expected_sha in files.items():
            target = (stage / rel).resolve()
            if not target.is_relative_to(stage.resolve()) or not target.is_file():
                raise FileNotFoundError(f"bundle is missing declared file {rel!r}")
            verify_file_sha256(target, str(expected_sha))
            if target.suffix == ".safetensors":
                safetensors_files.append(target)
        if len(safetensors_files) != 1:
            raise ValueError(
                f"expected exactly 1 .safetensors adapter file, found {len(safetensors_files)}"
            )

        state = load_file(str(safetensors_files[0]))
        audit = audit_global_state_dict(state)

        key_matches = (
            True if expected_model_key is None else manifest.get("model_key") == expected_model_key
        )
        fp_matches = (
            True
            if (expected_fingerprint is None or not manifest.get("model_fingerprint"))
            else manifest.get("model_fingerprint") == expected_fingerprint
        )
        if not allow_mismatch and not key_matches:
            raise ValueError(
                f"bundle model_key {manifest.get('model_key')!r} does not match "
                f"active model {expected_model_key!r}"
            )
        if not allow_mismatch and not fp_matches:
            raise ValueError(
                "bundle base-weight fingerprint does not match the active model's weights"
            )

        return {
            "verified": True,
            "bundle_sha256": file_sha256(bundle),
            "bundle_type": btype,
            "model_key": manifest.get("model_key"),
            "model_fingerprint": manifest.get("model_fingerprint"),
            "compatible": key_matches and fp_matches,
            "style_leakage_audit": audit,
            "privacy_receipt": manifest.get("privacy_receipt"),
            "copy_check": manifest.get("copy_check"),
            "created_at": manifest.get("created_at"),
        }
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def merge_global_bundles(
    *,
    bundle_paths: Sequence[Path],
    out_adapter_path: Path,
    expected_model_key: str | None = None,
    expected_fingerprint: str | None = None,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Verify and uniformly average (FedAvg) 1+ peer global adapter bundles without sample counts.

    Under FFA-LoRA, frozen shared ``lora_A`` matrices must match across all peer bundles;
    ``lora_B`` matrices are averaged uniformly so no dataset sizes are ever leaked.
    """
    if not bundle_paths:
        raise ValueError("at least one global adapter bundle is required to merge")

    loaded_states: list[dict[str, torch.Tensor]] = []
    verifications: list[dict[str, Any]] = []
    stages: list[Path] = []
    try:
        for bpath in bundle_paths:
            ver = verify_global_bundle(
                bundle_path=bpath,
                expected_model_key=expected_model_key,
                expected_fingerprint=expected_fingerprint,
                allow_mismatch=allow_mismatch,
            )
            verifications.append(ver)

            stage = Path(tempfile.mkdtemp(prefix="fedlora-merge-"))
            stages.append(stage)
            safe_extract_tar(bpath, stage)
            st_files = list((stage / "payload").rglob("*.safetensors"))
            loaded_states.append(load_file(str(st_files[0])))

        # Ensure consistent model key, fingerprint, keys, and shared frozen A across peers.
        model_keys = {v["model_key"] for v in verifications}
        if len(model_keys) > 1:
            raise ValueError(f"cannot merge bundles from different models: {sorted(model_keys)}")
        fps = {v["model_fingerprint"] for v in verifications if v.get("model_fingerprint")}
        if len(fps) > 1:
            raise ValueError("cannot merge bundles trained on different base-weight fingerprints")

        ref_state = loaded_states[0]
        ref_keys = set(ref_state.keys())
        for idx, state in enumerate(loaded_states[1:], start=1):
            if set(state.keys()) != ref_keys:
                raise ValueError(f"bundle #{idx + 1} has mismatched adapter tensor keys")
            for k in ref_keys:
                if state[k].shape != ref_state[k].shape:
                    raise ValueError(
                        f"bundle #{idx + 1} tensor {k!r} shape {tuple(state[k].shape)} "
                        f"!= {tuple(ref_state[k].shape)}"
                    )
                if ".lora_A." in k and not torch.allclose(state[k], ref_state[k], atol=1e-6):
                    raise ValueError(
                        f"bundle #{idx + 1} has different shared frozen lora_A for {k!r}; "
                        "peers must share the same initial FFA-LoRA seed"
                    )

        merged: dict[str, torch.Tensor] = {}
        n = float(len(loaded_states))
        for k in sorted(ref_keys):
            if ".lora_A." in k:
                merged[k] = ref_state[k].contiguous()
            else:
                acc = sum(s[k].double() for s in loaded_states) / n
                merged[k] = acc.to(dtype=ref_state[k].dtype).contiguous()

        audit = audit_global_state_dict(merged)
        out_path = out_adapter_path.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        save_file(merged, str(tmp))
        tmp.replace(out_path)

        receipt = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "merged_at": datetime.now(UTC).isoformat(),
            "aggregation": "uniform_fedavg_ffa_lora",
            "peer_count": len(loaded_states),
            "model_key": next(iter(model_keys)),
            "model_fingerprint": next(iter(fps)) if fps else None,
            "output_path": str(out_path),
            "output_sha256": file_sha256(out_path),
            "style_leakage_audit": audit,
            "peer_bundles": [
                {
                    "filename": Path(p).name,
                    "bundle_sha256": v["bundle_sha256"],
                    "privacy_receipt": v.get("privacy_receipt"),
                }
                for p, v in zip(bundle_paths, verifications, strict=True)
            ],
        }
        receipt_path = out_path.parent / "merge_receipt.json"
        rtmp = receipt_path.with_suffix(".tmp")
        rtmp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        rtmp.replace(receipt_path)
        return receipt
    finally:
        for st in stages:
            shutil.rmtree(st, ignore_errors=True)
