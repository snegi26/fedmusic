#!/usr/bin/env bash
# Minimal end-to-end FedLoRA Music example on the toy backend.
#
# Runs completely offline on CPU with zero external model downloads:
#   1. Validates the environment with fedlora-doctor
#   2. Prepares two simulated clients (plus held-out eval files for client-0)
#   3. Runs a 2-client, 2-round DP federated simulation with Flower
#   4. Evaluates base/global/personal/fused held-out loss and generates a WAV clip
#
# Usage:
#   examples/toy_quickstart.sh [output-dir]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-${TMPDIR:-/tmp}/fedmusic-quickstart}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

cleanup() {
  FLWR_HOME="$OUT/flwr" "$REPO/env/local-superlink.sh" stop >/dev/null 2>&1 || true
}
trap cleanup EXIT

cd "$REPO"

echo "==> 1/5 Check environment"
fedlora-doctor

echo "==> 2/5 Create synthetic sample files and prepare 2 toy clients"
for i in 0 1; do
  mkdir -p "$OUT/songs/client-$i"
  for j in 1 2 3; do
    printf 'sample track client %s track %s\n' "$i" "$j" > "$OUT/songs/client-$i/track_$j.wav"
  done
  fedlora-prepare --model-backend toy \
    --audio-dir "$OUT/songs/client-$i" \
    --client-dir "$OUT/clients/client-$i"
done

mkdir -p "$OUT/songs/heldout-0"
for j in 1 2; do
  printf 'heldout track %s\n' "$j" > "$OUT/songs/heldout-0/heldout_$j.wav"
done
fedlora-prepare --model-backend toy --split eval \
  --audio-dir "$OUT/songs/heldout-0" \
  --client-dir "$OUT/clients/client-0"

echo "==> 3/5 Run 2-client, 2-round federated training (toy backend, CPU)"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
export FLWR_HOME="$OUT/flwr"
mkdir -p "$FLWR_HOME"
"$REPO/env/local-superlink.sh" start >/dev/null
cat > "$FLWR_HOME/config.toml" <<'EOF'
[superlink]
default = "fedlora-sim"

[superlink.fedlora-sim]
address = ":local:"
EOF
cat > "$OUT/run.toml" <<EOF
model-backend = "toy"
model-root = ""
clients-root = "$OUT/clients"
server-output-dir = "$OUT/server_out"
num-server-rounds = 2
min-train-nodes = 2
min-available-nodes = 2
local-steps = 5
dp-noise-multiplier = 4.0
EOF

flwr run . fedlora-sim --run-config "$OUT/run.toml" --stream \
  --federation-config "num-supernodes=2 client-resources-num-cpus=1 client-resources-num-gpus=0"

echo "==> 4/5 Evaluate client-0 variants (base / global / personal / fused)"
fedlora-eval --model-backend toy \
  --client-dir "$OUT/clients/client-0" \
  --skip-generation \
  --out-dir "$OUT/report"

echo "==> 5/5 Generate a 1-second toy WAV clip with the fused adapter"
fedlora-generate --model-backend toy \
  --client-dir "$OUT/clients/client-0" \
  --caption "warm lo-fi hip hop, dusty drums" \
  --duration 1 \
  --seed 42 \
  --out-dir "$OUT/generated"

echo ""
echo "Done! Outputs written under: $OUT"
echo "  Global adapter : $OUT/server_out/global_adapter.safetensors"
echo "  Privacy ledger : $OUT/clients/client-0/state/privacy_ledger.json"
echo "  Eval report    : $OUT/report/report.json"
echo "  Generated WAV  : $OUT/generated/"
