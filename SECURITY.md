# Security Policy

## Supported Versions

Security and privacy fixes are applied to the `main` branch and the latest tagged release.

| Version | Supported |
| --- | --- |
| `main` (development) | Yes |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please **do not** report security or privacy vulnerabilities through public GitHub issues.

Instead, report them privately using one of the following channels:

1. **GitHub Security Advisories (preferred):** Use the *Security → Advisories → Report a vulnerability* workflow on `https://github.com/snegi26/fedmusic`.
2. **Direct maintainer contact:** If private advisories are unavailable, open a minimal private note or contact the repository owner (`@snegi26`) without including exploit details publicly.

Please include:
- A clear description of the issue and affected component(s).
- Steps to reproduce or a minimal proof of concept.
- Potential security or privacy impact (e.g., leakage of client audio/adapters, DP accounting bypass, arbitrary backend loading).

We aim to acknowledge reports within 5 business days and coordinate a fix and disclosure timeline with you.

## Security & Privacy Model

`fedlora-music` is designed around explicit client-side trust boundaries:

- **Untrusted server / wire:** Differential privacy clipping and Gaussian noise are applied on the client before any update leaves the node. Raw audio, latents, captions, sample counts, training losses, and personal adapters stay local.
- **Client policy precedence:** `LocalPolicy` (`node_config.toml`) always overrides looser operator settings (`epsilon-budget`, `min-noise-multiplier`, `max-dp-delta`, `allowed-backends`).
- **Backend allowlist & import isolation:** Clients reject disallowed backends before importing backend code. Backend names are resolved from built-ins or installed entry points, never arbitrary module paths.
- **Weight fingerprinting:** Clients verify the server's base-model fingerprint before training so mismatched weights cannot silently corrupt aggregation.
- **Identity keys:** `fedlora-identity` writes ECDSA P-384 private keys with `0600` permissions inside a `0700` directory. Never share `supernode_key` (only `supernode_key.pub`).
- **Flower App Bundle (FAB) trust:** In deployment mode, the operator's FAB supplies the `ClientApp` code executed by SuperNodes. Only join operators you trust or enforce signed bundles (`flower-supernode --trusted-entities`) and keep runtime dependency installation disabled.
- **Known limits:** Simulation mode shares one process and disk across virtual clients and does not enforce inter-client isolation. The Gaussian noise sampler uses PyTorch's PRNG seeded from `secrets`; high-assurance deployments should consider a cryptographically secure Gaussian sampler and secure aggregation.
