"""Create this client's SuperNode identity key pair (ECDSA P-384, OpenSSH format).

The private key never leaves the client. Send the ``.pub`` file to the federation
operator, who registers it with ``flwr supernode register <file> <connection>``.

    python -m fedlora_music.identity --out-dir <data-dir>/keys
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

KEY_NAME = "supernode_key"
SIGNATURE_ALGORITHM = "ecdsa-p384-sha384"


def public_key_fingerprint(public_key_text: str) -> str:
    """Return a canonical ``SHA256:<hex>`` fingerprint for an OpenSSH public key."""
    pub = serialization.load_ssh_public_key(public_key_text.strip().encode("utf-8"))
    if not isinstance(pub, ec.EllipticCurvePublicKey):
        raise ValueError("expected an OpenSSH ECDSA public key")
    canonical = pub.public_bytes(serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH)
    return "SHA256:" + hashlib.sha256(canonical).hexdigest()


def sign_payload(private_key_path: Path, payload: bytes) -> dict[str, str]:
    """Sign ``payload`` with the local OpenSSH ECDSA P-384 private key."""
    from fedlora_music.security import check_private_key_permissions

    key_path = private_key_path.expanduser().resolve()
    check_private_key_permissions(key_path)
    priv = serialization.load_ssh_private_key(key_path.read_bytes(), password=None)
    if not isinstance(priv, ec.EllipticCurvePrivateKey):
        raise ValueError(f"identity key at {key_path} is not an ECDSA private key")

    sig = priv.sign(payload, ec.ECDSA(hashes.SHA384()))
    pub_bytes = priv.public_key().public_bytes(
        serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
    )
    pub_text = pub_bytes.decode("utf-8")
    return {
        "algorithm": SIGNATURE_ALGORITHM,
        "public_key": pub_text,
        "key_fingerprint": "SHA256:" + hashlib.sha256(pub_bytes).hexdigest(),
        "signature_b64": base64.b64encode(sig).decode("ascii"),
    }


def verify_payload(payload: bytes, signature_block: Mapping[str, Any]) -> dict[str, Any]:
    """Verify an ECDSA P-384 ``signature_block`` over ``payload``."""
    algo = signature_block.get("algorithm")
    if algo != SIGNATURE_ALGORITHM:
        raise ValueError(f"unsupported signature algorithm {algo!r}")
    pub_text = str(signature_block.get("public_key", "")).strip()
    sig_b64 = str(signature_block.get("signature_b64", "")).strip()
    if not pub_text or not sig_b64:
        raise ValueError("signature block is missing public_key or signature_b64")

    pub = serialization.load_ssh_public_key(pub_text.encode("utf-8"))
    if not isinstance(pub, ec.EllipticCurvePublicKey):
        raise ValueError("signer public_key is not an ECDSA public key")
    canonical = pub.public_bytes(serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH)
    computed_fp = "SHA256:" + hashlib.sha256(canonical).hexdigest()
    declared_fp = signature_block.get("key_fingerprint")
    if declared_fp and declared_fp != computed_fp:
        raise ValueError("signature key_fingerprint does not match signer public_key")

    try:
        sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
        pub.verify(sig_bytes, payload, ec.ECDSA(hashes.SHA384()))
    except (ValueError, InvalidSignature) as exc:
        raise ValueError("invalid ECDSA signature over bundle manifest") from exc

    return {
        "valid": True,
        "algorithm": SIGNATURE_ALGORITHM,
        "public_key": canonical.decode("utf-8"),
        "key_fingerprint": computed_fp,
    }


def ensure_identity(out_dir: Path) -> tuple[Path, str]:
    """Return ``(private_key_path, public_key_text)``, creating the pair if missing."""
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    priv, pub = out_dir / KEY_NAME, out_dir / f"{KEY_NAME}.pub"
    if not priv.is_file():
        key = ec.generate_private_key(ec.SECP384R1())
        fd = os.open(priv, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(
                key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.OpenSSH,
                    serialization.NoEncryption(),
                )
            )
        pub.write_bytes(
            key.public_key().public_bytes(
                serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
            )
            + b"\n"
        )
    else:
        from fedlora_music.security import check_private_key_permissions

        check_private_key_permissions(priv)
    return priv, pub.read_text().strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    _, public = ensure_identity(args.out_dir.expanduser().resolve())
    print(public)
    return 0


if __name__ == "__main__":
    sys.exit(main())
