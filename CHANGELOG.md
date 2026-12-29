# Changelog

All notable changes to FedMusic (`fedlora-music`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-29

### Added
- **Vendor-neutral Local Web Studio (`fedlora-web` / `fedlora_music_web`)**:
  - Loopback-only (`127.0.0.1`) FastAPI backend + vanilla HTML/CSS/ES-module studio UI with cross-origin mutation guard and zero Node/npm build step.
  - **Safe Weight Sharing**: hard API & UI lockouts blocking `personal`/`fused` export (`403 StyleLeakageError`), live $\varepsilon$ budget preview, client-side DP clipping + Gaussian noise over `global` `lora_B`, SHA-256 Privacy & Style-Isolation Receipt, and serverless peer-to-peer bundle verification & merge.
  - **Cryptographic Bundle Signing & Trusted Peers**: ECDSA P-384 signatures embedded inside exported `.tar.gz` bundles, local `trusted_peers.json` registry with public-key fingerprints, optional `require_signed` / `require_trusted` enforcement, and a configurable pre-export CLAP copy-similarity leakage gate.
  - **Byzantine-Robust Aggregation**: coordinate-wise `median` and `trimmed_mean` aggregation alongside uniform `mean` in both Flower `server_app` (`aggregation-method`) and peer bundle merging.
  - **Multi-Style Personal Profiles & Live Blending**: named local personal style profiles (`ModelStore`) and independent `global_scale` / `personal_scale` fusion multipliers in `export_fused_adapter` and the A/B Listening Studio.
  - **Zero-CLI Library & Prep tab**: upload/select local audio tracks, edit captions/lyrics, assign `train`/`eval` splits, and run local latent preparation directly from the browser.
- **Phase 4 Product & Platform Maturity**:
  - Strict typed configuration validation (`AdapterSpec`, `ModelSpec`, `PrivacySpec`, `TrainSpec`, `FedLoRAConfig`) with actionable error messages.
  - Security hardening module (`fedlora_music/security.py`): `0600` private key permission checks, tar slip / symlink-escape rejection, SHA-256 verification, and secret redaction.
  - Server checkpoint resume (`resume = true`) with fingerprint & SHA-256 validation, stale `.tmp` cleanup, and accelerator memory release.
  - Export/import CLIs (`fedlora-export`, `fedlora-import`) with private-weight guardrails.
  - Production deployment guide (`docs/DEPLOYMENT.md`) covering local, Lima VM, gVisor sandbox, and TLS SuperLink/SuperNode setups.
- **Phase 3 Reproducibility & Evaluation**:
  - Provenance manifests, trade-off reports, SVG privacy-vs-utility plots (`fedlora_music/reporting.py`), CPU `toy` baseline (`benchmarks/baselines/toy-synthetic-eras/`), and CI experiment smoke runs.
- **Phase 1 & 2 Onboarding, Testing & Security Gates**:
  - Minimal zero-download `examples/minimal_toy_demo.sh` walkthrough, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub issue/PR templates, expanded test suite with ≥85% coverage gate, Bandit, `pip-audit`, and GPL/AGPL license checks.
- **Phase 5 Release & Governance**:
  - `CHANGELOG.md`, `GOVERNANCE.md`, `VISION.md`, and automated tag-triggered release workflow (`.github/workflows/release.yml`).

## [0.1.0] - 2026-12-28

### Added
- Initial dual-adapter FFA-LoRA federated music personalization (`global` + private `personal` LoRA) built on Flower, PEFT, and ACE-Step 1.5.
- Client-level Gaussian DP clipping, noise injection, and cross-model `privacy_ledger.json` accounting (`fedlora_music/privacy.py`).
- Client-side `LocalPolicy` (`node_config.toml`) enforcing noise floors, $\varepsilon$ ceilings, and backend allowlists.
- Pluggable `ModelBackend` interface with `acestep` and `toy` backends, local evaluation CLI (`fedlora-eval`), FMA benchmark harness, and Toga desktop client (`fedlora_music_ui`).
