## Summary

<!-- Describe what this pull request changes and why. -->

Closes #

## Changes

- 

## Verification

- [ ] `ruff check . && ruff format --check .`
- [ ] `shellcheck -x -S style env/*.sh env/*/*.sh examples/*.sh`
- [ ] `pytest --cov --cov-report=term-missing`
- [ ] `env/smoke.sh --no-tests` (toy end-to-end federation, evaluation, and generation)

## Privacy & Security Checklist

- [ ] No raw audio, latents, captions, sample counts, training losses, or personal adapters leave the client.
- [ ] Client-side `LocalPolicy` (`node_config.toml`) remains stricter than or equal to operator `run_config`.
- [ ] Any new backend is lazily imported and gated by `allowed-backends` and weight fingerprinting.
- [ ] Documentation updated (`README.md`, `experiments/README.md`, etc.) where behavior or config changed.
