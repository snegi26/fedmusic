# Governance

This document describes how FedMusic (`fedlora-music`) is maintained, how technical and privacy decisions are made, and how contributors can propose changes or research directions.

## Project Roles

- **Maintainers** review pull requests, enforce privacy and security invariants, cut releases, and steward the roadmap.
- **Contributors** open issues, submit pull requests, review designs, run benchmarks, or author third-party `ModelBackend` plugins.

## Decision-Making Process

1. **Routine fixes and small enhancements** proceed directly via pull request and require passing CI (`lint`, `security-and-licenses`, Python 3.11 & 3.12 test suites with ≥85% coverage) plus maintainer review.
2. **Architectural, privacy, or protocol changes** (for example: changes to DP accounting, bundle manifest schemas, `LocalPolicy` semantics, or `ModelBackend` contracts) should start as a GitHub issue labeled `enhancement` or `rfc` describing:
   - Motivation and threat-model impact
   - Backwards compatibility with existing `privacy_ledger.json` and adapter checkpoints
   - Test and verification strategy
3. **Privacy-invariant veto**: Any change that weakens client-side privacy guarantees—such as allowing a server to override `LocalPolicy` floors, leaking sample counts/losses, or exporting `personal`/`fused` weights through a safe-sharing surface—must be rejected unless explicitly isolated behind opt-in, clearly documented mechanisms with full test coverage.

## Routes for Participation

- **Bug reports**: Open an issue using the Bug Report template with reproduction steps, `fedlora-doctor` output, and environment details.
- **Feature proposals & research ideas**: Open an issue using the Feature Request template or reference the active roadmap issue.
- **Security & privacy disclosures**: Follow [SECURITY.md](SECURITY.md) rather than filing public issues for exploitable vulnerabilities or privacy leaks.
- **Code of Conduct**: All interactions are governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Release Policy

- FedMusic follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html):
  - `MAJOR` for breaking changes to on-disk ledger/bundle schemas or public Python/CLI APIs
  - `MINOR` for new backends, UI capabilities, aggregation methods, or backwards-compatible CLI/API additions
  - `PATCH` for bug fixes, security patches, and documentation updates
- Releases are cut from a green `main` branch via signed/annotated `vX.Y.Z` tags, triggering `.github/workflows/release.yml` to build wheels/sdists, verify package metadata (`twine check`), generate `SHA256SUMS.txt`, and publish GitHub Release artifacts.
