"""Style-safe DP weight sharing, ECDSA bundle signing, trusted peers, and robust merge.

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

Authenticity & robustness:
    * Exported bundles are optionally (by default) signed with the node's ECDSA P-384
      identity key (``signature.json`` over canonical ``manifest.json`` bytes).
    * Incoming peer bundles can be checked against ``trusted_peers.json`` and combined
      using uniform ``mean``, coordinate-wise ``median``, or ``trimmed_mean``.
"""

from __future__ import annotations

import io
import json
import math
import shutil
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from fedlora_music import identity as identity_mod
from fedlora_music.adapters import GLOBAL, PERSONAL, is_param_of
from fedlora_music.aggregation import aggregate_state_dicts, validate_aggregation_config
from fedlora_music.config import LocalPolicy, PrivacySpec
from fedlora_music.privacy import PrivacyLedger, privatize_update
from fedlora_music.reproducibility import file_sha256, package_version
from fedlora_music.security import safe_extract_tar, verify_file_sha256
from fedlora_music.store import ClientStore, ModelStore

SAFE_BUNDLE_TYPE = "safe_global_share"
ACCEPTED_BUNDLE_TYPES = frozenset({SAFE_BUNDLE_TYPE, "adapter"})
BUNDLE_SCHEMA_VERSION = 2


class StyleLeakageError(PermissionError):
    """Raised when an export or import attempts to include personal/style weights."""


class BudgetRefusedError(PermissionError):
    """Raised when a DP-sanitized share would exceed the client's epsilon budget."""


class SignatureTrustError(PermissionError):
    """Raised when a bundle fails signature or trusted-peer enforcement."""


def _canonical_manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")


class TrustedPeerStore:
    """Local trusted-peers registry stored at ``<client_dir>/trusted_peers.json``."""

    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()

    def list_peers(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        peers = raw.get("peers", []) if isinstance(raw, dict) else []
        return [p for p in peers if isinstance(p, dict) and p.get("key_fingerprint")]

    def _save(self, peers: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"schema_version": 1, "peers": peers}, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def add_peer(self, name: str, public_key: str) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("peer name must be non-empty")
        fp = identity_mod.public_key_fingerprint(public_key)
        clean_pub = public_key.strip()
        peers = [p for p in self.list_peers() if p.get("key_fingerprint") != fp]
        entry = {
            "name": clean_name,
            "public_key": clean_pub,
            "key_fingerprint": fp,
            "added_at": datetime.now(UTC).isoformat(),
        }
        peers.append(entry)
        self._save(peers)
        return entry

    def remove_peer(self, key_fingerprint: str) -> bool:
        target = key_fingerprint.strip()
        peers = self.list_peers()
        kept = [p for p in peers if p.get("key_fingerprint") != target]
        if len(kept) == len(peers):
            return False
        self._save(kept)
        return True

    def find_by_fingerprint(self, key_fingerprint: str) -> dict[str, Any] | None:
        for peer in self.list_peers():
            if peer.get("key_fingerprint") == key_fingerprint:
                return peer
        return None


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


def _check_copy_gate(
    copy_info: Mapping[str, Any] | None, max_copy_similarity: float | None
) -> tuple[bool, str | None]:
    if max_copy_similarity is None:
        return False, None
    if not (0.0 < max_copy_similarity <= 1.0) or math.isnan(max_copy_similarity):
        raise ValueError(f"max_copy_similarity must be in (0, 1], got {max_copy_similarity}")
    if copy_info is None:
        return False, None
    max_sim = copy_info.get("max_similarity")
    if isinstance(max_sim, (int, float)) and float(max_sim) > max_copy_similarity:
        return True, (
            f"Style-leakage copy gate blocked share: latest copy-screen max similarity "
            f"{float(max_sim):.3f} exceeds ceiling {max_copy_similarity:.3f}."
        )
    return False, None


def _write_bundle(
    out_path: Path,
    manifest: dict[str, Any],
    adapter_file: Path,
    signature_block: dict[str, str] | None = None,
) -> Path:
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))
        if signature_block is not None:
            sig_bytes = json.dumps(signature_block, indent=2).encode("utf-8")
            sig_info = tarfile.TarInfo(name="signature.json")
            sig_info.size = len(sig_bytes)
            tf.addfile(sig_info, io.BytesIO(sig_bytes))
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
    max_copy_similarity: float | None = None,
) -> dict[str, Any]:
    """Compute privacy budget impact, source availability, and copy-check status before sharing."""
    if source not in {"client_dp", "server"}:
        raise ValueError(f"share source must be 'client_dp' or 'server', got {source!r}")

    effective = policy.effective_privacy(privacy)
    store = ClientStore(client_dir.expanduser().resolve())
    local = store.model(model_key)
    ledger = PrivacyLedger.load(store.ledger_path)
    eps_before = ledger.epsilon(effective.delta)
    copy_info = latest_copy_check(local)
    copy_blocked, copy_reason = _check_copy_gate(copy_info, max_copy_similarity)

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

    if allowed and copy_blocked:
        allowed = False
        reason = copy_reason

    return {
        "source": source,
        "allowed": allowed,
        "reason": reason,
        "source_path": str(src_path) if src_path else None,
        "source_exists": bool(src_path and src_path.is_file()),
        "copy_gate_blocked": copy_blocked,
        "max_copy_similarity": max_copy_similarity,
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
        "copy_check": copy_info,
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
    sign: bool = True,
    max_copy_similarity: float | None = None,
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
    resolved_client = client_dir.expanduser().resolve()
    store = ClientStore(resolved_client)
    local = store.model(model_key)
    ledger = PrivacyLedger.load(store.ledger_path)
    eps_before = ledger.epsilon(effective.delta)
    copy_info = latest_copy_check(local)
    copy_blocked, copy_reason = _check_copy_gate(copy_info, max_copy_similarity)
    if copy_blocked:
        raise StyleLeakageError(copy_reason or "copy-similarity gate blocked export")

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

        signature_block: dict[str, str] | None = None
        if sign:
            priv_path, _ = identity_mod.ensure_identity(resolved_client / "keys")
            signature_block = identity_mod.sign_payload(
                priv_path, _canonical_manifest_bytes(manifest)
            )

        bundle_path = _write_bundle(out_path, manifest, sanitized_path, signature_block)
        manifest["bundle_sha256"] = file_sha256(bundle_path)
        manifest["bundle_filename"] = bundle_path.name
        manifest["signature"] = (
            {
                "signed": True,
                "algorithm": signature_block["algorithm"],
                "key_fingerprint": signature_block["key_fingerprint"],
            }
            if signature_block is not None
            else {"signed": False, "algorithm": None, "key_fingerprint": None}
        )
        return bundle_path, manifest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def verify_global_bundle(
    *,
    bundle_path: Path,
    expected_model_key: str | None = None,
    expected_fingerprint: str | None = None,
    allow_mismatch: bool = False,
    trusted_peers: TrustedPeerStore | None = None,
    require_signed: bool = False,
    require_trusted: bool = False,
) -> dict[str, Any]:
    """Verify archive safety, SHA-256 checksums, ECDSA signature, zero personal weights, and fit."""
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

        # Verify optional detached ECDSA P-384 signature over canonical manifest JSON.
        sig_path = stage / "signature.json"
        sig_info: dict[str, Any] = {
            "signed": False,
            "valid": False,
            "algorithm": None,
            "key_fingerprint": None,
            "trusted": False,
            "peer_name": None,
        }
        if sig_path.is_file():
            sig_block = json.loads(sig_path.read_text(encoding="utf-8"))
            try:
                verified = identity_mod.verify_payload(
                    _canonical_manifest_bytes(manifest), sig_block
                )
            except ValueError as exc:
                raise SignatureTrustError(f"rejected tampered bundle signature: {exc}") from exc
            fp = verified["key_fingerprint"]
            peer = trusted_peers.find_by_fingerprint(fp) if trusted_peers is not None else None
            sig_info = {
                "signed": True,
                "valid": True,
                "algorithm": verified["algorithm"],
                "key_fingerprint": fp,
                "public_key": verified["public_key"],
                "trusted": peer is not None,
                "peer_name": peer["name"] if peer is not None else None,
            }

        if (require_signed or require_trusted) and not sig_info["signed"]:
            raise SignatureTrustError(
                "rejected unsigned bundle: local verification requires signed peer bundles"
            )
        if require_trusted and not sig_info["trusted"]:
            raise SignatureTrustError(
                f"rejected untrusted signer {sig_info['key_fingerprint']}; "
                "add this peer's public key to Trusted Peers first"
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
            "signature": sig_info,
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
    method: str = "mean",
    trim_ratio: float = 0.2,
    trusted_peers: TrustedPeerStore | None = None,
    require_signed: bool = False,
    require_trusted: bool = False,
) -> dict[str, Any]:
    """Verify and robustly aggregate 1+ peer global adapter bundles without sample counts.

    Under FFA-LoRA, frozen shared ``lora_A`` matrices must match across all peer bundles;
    ``lora_B`` matrices are combined via ``mean``, coordinate-wise ``median``, or
    ``trimmed_mean`` so dataset sizes are never leaked and outlier peers are damped.
    """
    validate_aggregation_config(method, trim_ratio)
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
                trusted_peers=trusted_peers,
                require_signed=require_signed,
                require_trusted=require_trusted,
            )
            verifications.append(ver)

            stage = Path(tempfile.mkdtemp(prefix="fedlora-merge-"))
            stages.append(stage)
            safe_extract_tar(bpath, stage)
            st_files = list((stage / "payload").rglob("*.safetensors"))
            loaded_states.append(load_file(str(st_files[0])))

        # Ensure consistent model key and base fingerprint across peers.
        model_keys = {v["model_key"] for v in verifications}
        if len(model_keys) > 1:
            raise ValueError(f"cannot merge bundles from different models: {sorted(model_keys)}")
        fps = {v["model_fingerprint"] for v in verifications if v.get("model_fingerprint")}
        if len(fps) > 1:
            raise ValueError("cannot merge bundles trained on different base-weight fingerprints")

        merged = aggregate_state_dicts(
            loaded_states,
            method=method,
            trim_ratio=trim_ratio,
            check_frozen_a=True,
        )

        audit = audit_global_state_dict(merged)
        out_path = out_adapter_path.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        save_file(merged, str(tmp))
        tmp.replace(out_path)

        agg_label = "uniform_fedavg_ffa_lora" if method == "mean" else f"{method}_ffa_lora"
        receipt = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "merged_at": datetime.now(UTC).isoformat(),
            "aggregation": agg_label,
            "aggregation_method": method,
            "trim_ratio": trim_ratio if method == "trimmed_mean" else None,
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
                    "signature": v.get("signature"),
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
