# Data experiments: older recordings, genres and eras

How does federated personalization behave when clients hold very different music:
old recordings next to modern ones, one genre per client or a mix, the same music on
different recording media? These experiments answer that on public or your own data,
reusing the benchmark pipeline (prepare → federated training → evaluation) and adding
two things:

- **Simulated recording media** (`fedlora_music/experiments/vintage.py`): modern
  audio degraded to sound like a 1920s shellac disc, 1950s tape, a 1970s LP or a
  1980s cassette (bandwidth, hiss, crackle, wow and flutter, saturation, mono). This
  separates the *sound of the medium* from the *style of the music*, which real old
  recordings always mix together.
- **Era descriptors** (`fedlora_music/experiments/features.py`): bandwidth, rolloff,
  high-frequency energy, dynamic range, crackle rate and stereo width, measured on the
  generated audio. The report's **era gap** is how much closer a client's generations
  are to its own held-out songs' sound than to other clients'. Positive means the
  model learned that client's era or medium.

## Experiments

| File | Question | Data |
|---|---|---|
| `synthetic-eras.toml` | Does the pipeline work? (tones, one medium per client) | `fedlora-experiment synth`, no download |
| `genre-noniid.toml` | How much does genre skew across clients matter? Sweeps `mix` 0 → 0.5 → 1 | FMA medium |
| `historic-vs-modern.toml` | Do clients with old recordings gain from, or get drowned out by, modern ones? | FMA medium |
| `simulated-media.toml` | Is the "old sound" learned separately from the music? Same genre, four media | FMA small |
| `eras-by-year.toml` | Template: your own collection, one client per recording decade | your folders |

`mix` controls genre skew: at 0 each client trains only on its own genre or era
(non-IID); at 1 training tracks are shuffled across clients (IID). Held-out tracks
always stay the client's own, so style is measured against what the client is.

## Running

Start with the synthetic experiment on the toy model (a few minutes on CPU):

```bash
env/local-superlink.sh start                       # see README "Run in simulation"
fedlora-experiment synth --out ../synth-music
fedlora-experiment run experiments/synthetic-eras.toml --out ../fedlora-exp \
  --model-backend toy --sigmas 4 --rounds 2 --num-gpus 0 --no-embeddings --duration 2
cat ../fedlora-exp/synthetic-eras/report.md
```

Then real data with ACE-Step. Download `fma_metadata.zip` and `fma_medium.zip` from
the [FMA repository](https://github.com/mdeff/fma) and unzip them into one folder:

```bash
fedlora-experiment plan experiments/historic-vs-modern.toml --out ../fedlora-exp \
  --data-root ~/datasets/fma                       # check the client table first
fedlora-experiment run experiments/historic-vs-modern.toml --out ../fedlora-exp \
  --data-root ~/datasets/fma --model-root ../ACE-Step-1.5 --sigmas 2,4,8 --rounds 10
```

`run` accepts every `fedlora-benchmark` option (noise levels, rounds, GPUs, stages,
samples per prompt). Every stage resumes where it stopped; `fedlora-experiment report
--out ../fedlora-exp/<name>` rebuilds `report.md`, `results.csv` (style metrics per
setting) and `era_features.csv` (per client and model). Keep `--out` outside this
repository so `flwr run` does not bundle the audio. Reading MP3 (FMA) needs
`soundfile`, which ACE-Step's environment already has.

## Your own older music

Arrange it as `my-music/<genre>/<files>` and, for era experiments, add
`my-music/metadata.csv`:

```csv
path,genre,year,artist,caption
blues/robert-johnson-cross-road.flac,blues,1936,Robert Johnson,"delta blues, acoustic guitar, 1930s"
jazz/take-five.mp3,jazz,1959,Dave Brubeck Quartet,"cool jazz, 5/4, 1950s"
```

Copy `eras-by-year.toml`, point `root` at your folder and adjust the clients' `genres`
and `years`. Client filters combine `genres` (any of), `years` (inclusive range; tracks
without a year never match), `artists` (substring) and an optional `vintage` medium.
Tracks are never shared between clients.

## Reading the results

`fedlora-experiment report` and `fedlora-benchmark` emit:
- `report.md` / `results.md` — human-readable tables covering per-setting metrics, **Model variant comparison** (`base` vs `global` vs `personal` vs `fused`), **Privacy–budget vs utility trade-off** (ordered from strictest to loosest ε), **Era signature**, and **Provenance**.
- `summary.json` / `results.json` — machine-readable JSON summaries (`schema_version = 1`) with dataset version/subset, SHA-256 checksums, preprocessing parameters, seeds, model fingerprint, and aggregated metrics.
- `results.csv` and `era_features.csv` — flat CSV tables for custom analysis.
- `plots/privacy_utility.svg` and `plots/variant_comparison.svg` — standalone SVG plots (generated with zero external plotting dependencies).

Key metrics:
- **personalization_gap / top1** (CLAP style, needs embeddings): each client's
  generations sit closer to its own music than to others'. Expect it to shrink as
  `mix` grows.
- **heldout_loss** per model (`base`, `global`, `personal`, `fused`): comparable within one
  backend only; lower is better.
- **era gap**: in `simulated-media`, a positive era gap with a near-zero style gap
  means the adapters learned the medium, not the music.

### Expected metrics for each supplied experiment

| Experiment | Primary question | Expected directional behavior (ACE-Step 1.5) | Variant ranking (`heldout_loss` / style) | Privacy–utility behavior (higher σ → lower ε) |
|---|---|---|---|---|
| `synthetic-eras.toml` | Pipeline & era-feature plumbing without downloads | `mix-0` cleanly separates synthetic genres & media; `mix-1` mixes genres across clients while keeping each client's own medium. On the `toy` backend, validates deterministic `partition.json`, ledger ε, and report/SVG generation (not musical quality). | Plumbing check on `toy`; see published baseline in [benchmarks/baselines/toy-synthetic-eras/](../benchmarks/baselines/toy-synthetic-eras/report.md). | Larger σ lowers ε monotonically; `global` gets noisier while `personal` stays noise-free. |
| `genre-noniid.toml` | Effect of genre skew (`mix = 0 → 0.5 → 1.0`) | `personalization_gap` and `personalization_top1` are highest at `mix = 0` (non-IID) and shrink toward `0` as `mix → 1` (IID), while `global` held-out loss improves as data becomes more IID. | `mix = 0`: `fused` / `personal` beat `global` and `base`; `mix = 1`: `global` narrows the gap to `fused`. | Higher σ degrades `global` more than `personal`/`fused`, since client style lives in the noise-free `personal` adapter. |
| `historic-vs-modern.toml` | Do historic-recording clients benefit or get drowned out by modern genres? | Positive `personalization_gap` and `era_gap` for `historic-a` / `historic-b` when `fused` or `personal` adapters are active; `global` alone drifts toward the modern majority. | `fused` ≈ `personal` > `global` > `base` on historic clients; check whether `fused` improves over `personal` via shared musical prior. | Raising σ reduces shared `global` drift on minority historic clients at the cost of slower global convergence. |
| `simulated-media.toml` | Can adapters separate recording medium from musical style? | Because all 4 clients share `Folk`, CLAP style `personalization_gap` should stay modest while acoustic `era_gap` (bandwidth, hiss, crackle, stereo) is clearly positive (`> 0`). | `fused` / `personal` achieve positive `era_gap` on degraded media (`shellac-1920s`, `tape-1950s`, `vinyl-1970s`) compared to `base`. | Medium signature lives largely in `personal`, so `era_gap` stays resilient at higher σ (stricter ε). |
| `eras-by-year.toml` | Real multi-decade personal collection (`mix = 0` vs `1`) | Mirrors `genre-noniid` + `historic-vs-modern`: both style `personalization_gap` and acoustic `era_gap` should be positive at `mix = 0` and diminish at `mix = 1`. | `fused` and `personal` beat `base` and `global` on per-decade held-out loss and era distance. | Sweep `--sigmas 2,4,8` to choose an ε budget where `fused` retains utility over `base` without triggering copy screening (`copy_rate ≈ 0`). |

## Published baselines & CI smoke checks

- Reproducible CPU baseline results (`toy` backend on `synthetic-eras.toml`, σ ∈ {2, 4, 8}): [benchmarks/baselines/toy-synthetic-eras/report.md](../benchmarks/baselines/toy-synthetic-eras/report.md) ([`summary.json`](../benchmarks/baselines/toy-synthetic-eras/summary.json)).
- Offline CI smoke check validating all 5 supplied experiment definitions, provenance checksums, summaries, and SVG plots: `env/smoke-experiments.sh`.

## Caveats

- FMA's years are often upload or digitization dates, not recording dates; use the
  "Old-Time / Historic" genre, not `years`, to find old recordings there.
- The media profiles are coarse approximations for controlled experiments, not
  emulations of real devices.
- Copyright: FMA is Creative Commons (check each track's license before
  redistributing). For your own collection, only use recordings you have the
  rights to train on.
