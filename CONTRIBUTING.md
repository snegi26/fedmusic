# Contributing to FedLoRA Music

Thanks for your interest in contributing to **fedlora-music**! This guide covers local setup, testing, code style, and how to submit changes.

## Prerequisites

- Python **3.11** or **3.12** (`>=3.11,<3.13`)
- `git` and [uv](https://docs.astral.sh/uv/) (recommended) or `pip`
- No GPU or ACE-Step download is required to run the unit tests, linter, or toy federation checks.

## Development Setup

```bash
git clone https://github.com/snegi26/fedmusic.git
cd fedmusic
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]" shellcheck-py
fedlora-doctor
```

## Running Checks Locally

Before opening a pull request, make sure all local gates pass:

```bash
ruff check .
ruff format --check .
shellcheck -x -S style env/*.sh env/*/*.sh examples/*.sh
pytest --cov --cov-report=term-missing
env/smoke.sh --no-tests
```

The toy backend (`--model-backend toy`) exercises adapter injection, client-side DP, Flower federation rounds, evaluation, and audio generation completely offline on CPU.

## Project Layout

- `fedlora_music/` — core federated training, DP accounting, adapters, evaluation, benchmarks, experiments, and model backends (`backends/toy.py`, `backends/acestep.py`).
- `fedlora_music_ui/` — thin Toga desktop client that drives CLI commands in a subprocess.
- `experiments/` — declarative TOML definitions for genre, era, and vintage-media experiments.
- `env/` — reproducible Lima VM, gVisor sandbox, and Cloud Hypervisor microVM environments.
- `examples/` — self-contained quickstart examples.
- `tests/` — pytest unit, integration, and regression test suite.

## Pull Request Guidelines

1. Branch from `main` using a descriptive branch name (e.g., `fix/dp-ledger-edge-case` or `feat/new-backend`).
2. Keep pull requests focused and small enough to review clearly.
3. Add or update unit/integration tests for any behavior change, especially around:
   - client-side differential privacy (`fedlora_music/privacy.py`, `fedlora_music/client_app.py`),
   - local policy enforcement (`fedlora_music/config.py`),
   - model backend isolation and fingerprinting (`fedlora_music/backends/`).
4. Preserve privacy invariants: raw audio, latents, captions, sample counts, training losses, and personal adapters must **never** leave the client.
5. Update `README.md` or relevant docs when changing CLI flags, configuration keys, or workflows.
6. Follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Adding a Model Backend

New base models belong behind `fedlora_music.backends.ModelBackend` (see `fedlora_music/backends/base.py` and `fedlora_music/backends/toy.py`). Remember:

- Do **not** import heavy model dependencies at module import time; import them lazily inside methods.
- Provide a deterministic `fingerprint()` covering the exact base weights so mismatched clients refuse to participate.
- Document the weights license in `weights_license`.
- Add contract tests covering loading, fingerprinting, allowlist enforcement, and loss/generation behavior.

## Reporting Bugs or Security Issues

- For bugs and feature requests, use the GitHub issue templates.
- For security or privacy vulnerabilities, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.
