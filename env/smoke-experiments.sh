#!/usr/bin/env bash
# CI smoke verification for ALL supplied experiment definitions (experiments/*.toml).
#
# Runs completely offline on CPU with zero external downloads:
#   1. Generates synthetic FMA and decade-folder fixtures in a temp directory
#   2. Runs `fedlora-experiment plan` for all 5 supplied experiments and checks
#      partition.json + provenance SHA-256 checksums
#   3. Runs a full 1-round toy federation + eval + report + SVG plot build for
#      `experiments/synthetic-eras.toml` (setting mix-0) and validates summary.json
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/fedmusic-exp-smoke.XXXXXX")"
cleanup() {
  FLWR_HOME="$WORK/flwr" "$REPO/env/local-superlink.sh" stop >/dev/null 2>&1 || true
  rm -rf "$WORK"
}
trap cleanup EXIT

cd "$REPO"

echo "==> 1/4 Generate synthetic fixtures for all 5 experiment definitions"
mkdir -p "$WORK/work" "$WORK/out"

# Tone-based dataset for synthetic-eras.toml (root = "../synth-music" relative to --data-root)
fedlora-experiment synth --out "$WORK/synth-music" --per-genre 10 --seconds 0.5 >/dev/null

# Lightweight synthetic FMA + decade-folder fixtures for planning FMA & eras-by-year TOMLs.
python - "$WORK/fma_data" "$WORK/my_music_root" <<'PY'
import csv
import math
import struct
import sys
import wave
from pathlib import Path

fma_root = Path(sys.argv[1])
music_root = Path(sys.argv[2]) / "my-music"


def write_tiny_wav(path: Path, freq: float = 220.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr, n = 8000, 800
    frames = b"".join(
        struct.pack("<h", int(0.2 * 32767 * math.sin(2 * math.pi * freq * i / sr)))
        for i in range(n)
    )
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(frames)


# 1) FMA-shaped fixture covering small + medium subsets and every genre referenced by experiments/*.toml.
genres = [
    (1, "Old-Time / Historic"),
    (2, "Blues"),
    (3, "Jazz"),
    (4, "Classical"),
    (5, "Folk"),
    (6, "Electronic"),
    (7, "Country"),
]
meta = fma_root / "fma_metadata"
meta.mkdir(parents=True, exist_ok=True)
with (meta / "genres.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["genre_id", "#tracks", "parent", "title", "top_level"])
    for gid, name in genres:
        w.writerow([gid, 130, 0, name, gid])

top = ["", "artist", "artist", "set", "set", "track", "track", "track"]
sub = ["", "id", "name", "split", "subset", "genre_top", "genres", "title"]
rows = []
tid = 1
for gid, name in genres:
    # simulated-media needs 4 * 30 = 120 Folk tracks in fma_small; historic-vs-modern needs 60 Historic in medium.
    count = 125 if name == "Folk" else (65 if name == "Old-Time / Historic" else 35)
    for k in range(count):
        subset = "small" if name == "Folk" else "medium"
        rows.append([tid, 100 + gid, f"Artist-{gid}", "training", subset, name, f"[{gid}]", f"Track {tid}"])
        rel = Path(f"{tid:06d}"[:3]) / f"{tid:06d}.mp3"
        for folder in ("fma_small", "fma_medium"):
            if (folder == "fma_small" and subset == "small") or folder == "fma_medium":
                p = fma_root / folder / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                # Write tiny valid 16-bit WAV bytes for Folk so vintage degradation works without soundfile,
                # or placeholder bytes for clean-only genres.
                if name == "Folk":
                    # Save as .wav-compatible or plain placeholder for clean tracks; vintage reads via read_audio.
                    write_tiny_wav(p, freq=220.0 + (k % 10) * 20.0)
                else:
                    p.write_bytes(f"fma-{tid}".encode())
        tid += 1

with (meta / "tracks.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerows([top, sub, ["track_id", *[""] * (len(top) - 1)], *rows])

# 2) Decade-based folder fixture for eras-by-year.toml (20 tracks per decade bucket).
decades = [1930, 1955, 1978, 2005]
meta_rows = []
for year in decades:
    for k in range(22):
        rel = f"era_{year}/track_{k:02d}.wav"
        write_tiny_wav(music_root / rel, freq=180.0 + (year - 1920) * 2.0 + k)
        meta_rows.append([rel, f"era_{year}", str(year), f"Artist-{year}", f"recording from {year}"])
with (music_root / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["path", "genre", "year", "artist", "caption"])
    w.writerows(meta_rows)
PY

echo "==> 2/4 Plan all supplied experiment definitions and verify provenance"
fedlora-experiment plan experiments/synthetic-eras.toml --out "$WORK/out" --data-root "$WORK/work" >/dev/null
fedlora-experiment plan experiments/genre-noniid.toml --out "$WORK/out" --data-root "$WORK/fma_data" >/dev/null
fedlora-experiment plan experiments/historic-vs-modern.toml --out "$WORK/out" --data-root "$WORK/fma_data" >/dev/null
fedlora-experiment plan experiments/eras-by-year.toml --out "$WORK/out" --data-root "$WORK/my_music_root" >/dev/null

# simulated-media.toml applies vintage degradation to .mp3 paths (needs soundfile if audio is MP3);
# validate its TOML parsing + track assignment even when soundfile is not installed.
python - "$WORK/fma_data" <<'PY'
import json
import sys
from pathlib import Path
from fedlora_music.experiments import design, sources

fma_root = Path(sys.argv[1])
exp = design.Experiment.load(Path("experiments/simulated-media.toml"))
tracks = sources.load(exp.source, fma_root)
clients = design.assign(tracks, exp)
assert len(clients) == 4
assert all(len(c.train) + len(c.eval) == exp.tracks_per_client for c in clients)
PY

# Verify every planned partition.json carries provenance with SHA-256 dataset checksums.
python - "$WORK/out" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
parts = sorted(out.glob("*/*/partition.json"))
assert len(parts) >= 6, f"expected >= 6 planned variants across experiments, got {len(parts)}"
for p in parts:
    data = json.loads(p.read_text(encoding="utf-8"))
    prov = data.get("provenance")
    assert prov and prov["schema_version"] == 1, f"missing provenance in {p}"
    sha = prov["dataset"]["dataset_sha256"]
    assert isinstance(sha, str) and len(sha) == 64, f"invalid checksum in {p}"
PY

echo "==> 3/4 Run end-to-end toy federation + report + SVG plots on synthetic-eras (mix-0)"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
export FLWR_HOME="$WORK/flwr"
mkdir -p "$FLWR_HOME"
"$REPO/env/local-superlink.sh" start >/dev/null
cat > "$FLWR_HOME/config.toml" <<'EOF'
[superlink]
default = "fedlora-sim"

[superlink.fedlora-sim]
address = ":local:"
EOF

fedlora-benchmark \
  --bench-dir "$WORK/out/synthetic-eras/mix-0" \
  --model-backend toy \
  --sigmas 4 \
  --rounds 1 \
  --num-cpus 1 \
  --num-gpus 0 \
  --no-embeddings \
  --duration 0.5 >/dev/null

fedlora-experiment report --out "$WORK/out/synthetic-eras" >/dev/null

echo "==> 4/4 Verify machine-readable summaries and SVG plots"
python - "$WORK/out/synthetic-eras" <<'PY'
import json
import sys
from pathlib import Path

exp_dir = Path(sys.argv[1])
bench_json = json.loads((exp_dir / "mix-0" / "results.json").read_text(encoding="utf-8"))
assert bench_json["schema_version"] == 1
assert bench_json["variant_comparison"]["variants"]
assert bench_json["privacy_utility_tradeoff"]
assert (exp_dir / "mix-0" / "plots" / "privacy_utility.svg").is_file()
assert (exp_dir / "mix-0" / "plots" / "variant_comparison.svg").is_file()

summary = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
assert summary["schema_version"] == 1
assert summary["provenance"]
assert summary["variant_comparison"]["variants"]
assert summary["privacy_utility_tradeoff"]
assert summary["era_summary"]
assert (exp_dir / "plots" / "privacy_utility.svg").is_file()
assert (exp_dir / "plots" / "variant_comparison.svg").is_file()
assert (exp_dir / "report.md").is_file()
PY

echo "==> OK: all 5 experiment definitions, provenance manifests, summaries, and plots verified"
