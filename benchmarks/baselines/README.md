# Published Baseline Benchmark Results

This folder stores versioned, machine-readable baseline benchmark runs (`summary.json`, `results.csv`, `era_features.csv`, `report.md`, and `plots/*.svg`) so contributors can track regressions and compare privacy–utility trade-offs across releases.

## Available baselines

| Baseline | Backend | Dataset | Settings | Privacy sweep | Notes |
|---|---|---|---|---|---|
| [`toy-synthetic-eras/`](toy-synthetic-eras/report.md) | `toy` (CPU) | `fedlora-experiment synth` (4 genres × 10 clips, 2 s) | `mix-0` (non-IID), `mix-1` (IID) | σ ∈ {2, 4, 8}, 2 rounds, δ = 1e-5 | Deterministic plumbing & regression baseline (no GPU or downloads required). |

> **Note on real audio quality baselines:** The `toy` backend uses a 2-block MLP over hashed byte pairs and outputs sine tones, so its held-out losses and era descriptors validate end-to-end training, DP accounting, and reporting pipelines rather than perceptual music quality. Real music baselines require **ACE-Step 1.5** on a CUDA GPU (or Apple Silicon MPS) plus the **FMA** (`fma_small` / `fma_medium`) audio archives.

## Reproducing `toy-synthetic-eras`

```bash
env/local-superlink.sh start
fedlora-experiment synth --out ../synth-music --per-genre 10 --seconds 2.0
fedlora-experiment run experiments/synthetic-eras.toml \
  --out ../fedlora-exp \
  --data-root . \
  --model-backend toy \
  --sigmas 2,4,8 \
  --rounds 2 \
  --num-cpus 1 \
  --num-gpus 0 \
  --no-embeddings \
  --duration 1
env/local-superlink.sh stop
```

Compare the resulting `summary.json` provenance checksum (`dataset_sha256`), variant comparison, and privacy–utility table against [`toy-synthetic-eras/summary.json`](toy-synthetic-eras/summary.json).

## Publishing an ACE-Step 1.5 + FMA baseline

On a machine with ACE-Step 1.5 checkpoints and unzipped FMA archives:

```bash
env/local-superlink.sh start
fedlora-experiment run experiments/genre-noniid.toml \
  --out ../fedlora-exp \
  --data-root ~/datasets/fma \
  --model-root ../ACE-Step-1.5 \
  --sigmas 2,4,8 \
  --rounds 10
env/local-superlink.sh stop
```

Copy `report.md`, `summary.json`, `results.csv`, `era_features.csv`, and `plots/*.svg` into `benchmarks/baselines/acestep-<experiment-name>/` (never commit audio files or client adapters).
