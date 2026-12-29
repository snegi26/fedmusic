# Deployment Patterns for FedLoRA Music

This guide covers all four supported deployment patterns—from local development and isolated sandboxes to multi-machine production federations—along with credential hardening, checkpoint recovery, and adapter transfer.

## Choosing a deployment pattern

| Pattern | Isolation boundary | GPU access | Privacy boundary | Best for |
|---|---|---|---|---|
| **1. Local simulation** | Single process / host disk | Shared local CUDA / MPS / CPU | None (all virtual clients share one disk/process) | Development, benchmarks, experiments, CI |
| **2. Lima VM** (`env/lima/`) | Full Linux VM (macOS/Linux host) | CPU only | VM filesystem isolation | macOS development & Linux parity testing |
| **3. gVisor sandbox** (`env/gvisor/`) | User-space kernel (`runsc`), RO rootfs, no caps | Shared NVIDIA GPU (`nvproxy`) | Strong process/FS/network isolation | Joining a federation on a Linux GPU workstation |
| **4. Cloud Hypervisor microVM** (`env/cloud-hypervisor/`) | Hardware KVM VM | Dedicated NVIDIA GPU (VFIO passthrough) | Strongest client-side hardware isolation | High-assurance client joining untrusted operators |
| **5. Multi-machine production** | Physical/VM separation per client + TLS + SuperNode auth | Each client's own GPU / Apple Silicon | **Real client-level DP boundary** | Real multi-party music style federation |

---

## 1. Local Simulation (Single Machine)

Use local simulation to validate pipelines, run sweeps (`fedlora-benchmark`, `fedlora-experiment`), or test with the `toy` backend before touching a real federation.

```bash
# Always verify the environment first
fedlora-doctor

# Prevent Flower from installing a second CPU torch on every run
env/local-superlink.sh start
flwr run . fedlora-sim --stream \
  --federation-config "num-supernodes=2 client-resources-num-cpus=4 client-resources-num-gpus=1.0"
env/local-superlink.sh stop
```

- Set `client-resources-num-gpus=1.0` on a single GPU so simulated clients take turns (~5 GB VRAM per ACE-Step client).
- Keep benchmark and experiment `--out` directories **outside** the repository so `flwr run` does not package audio into the Flower App Bundle (FAB).

---

## 2. gVisor Sandbox (Linux + Shared NVIDIA GPU)

Runs each step under gVisor (`runsc`) with a read-only root filesystem, zero Linux capabilities, and network disabled except for `download` and `supernode`:

```bash
sudo env/gvisor/install-host.sh
C="docker compose -f env/gvisor/compose.yaml"
$C build dev acestep
$C run --rm smoke
$C run --rm gpu-check

# Pre-create folders as your regular user (avoid root-owned bind mounts)
mkdir -p .fedmusic/{data/keys,songs/train,songs/eval,models}
$C run --rm download
$C run --rm identity
cp env/gvisor/node_config.example.toml .fedmusic/data/node_config.toml
cp /path/to/ca.crt .fedmusic/data/keys/
$C run --rm prepare
SUPERLINK=fl.example.org:9092 $C run --rm supernode
```

See [env/README.md](../env/README.md#2-gvisor-sandbox-linux--nvidia) for `nvproxy` driver compatibility and proxy flags.

---

## 3. Cloud Hypervisor MicroVM (Linux + Dedicated NVIDIA GPU)

Dedicates an entire GPU to a hardware-isolated microVM via VFIO:

```bash
env/cloud-hypervisor/host-check.sh
env/cloud-hypervisor/image.sh
sudo GPU=0000:01:00.0 env/cloud-hypervisor/vfio-bind.sh
sudo GPU=0000:01:00.0 env/cloud-hypervisor/run.sh
# Connect and verify: ssh fed@192.168.249.2
sudo GPU=0000:01:00.0 env/cloud-hypervisor/vfio-unbind.sh
```

See [env/README.md](../env/README.md#3-cloud-hypervisor-microvm-linux--spare-nvidia-gpu) for IOMMU/kernel prerequisites.

---

## 4. Production Multi-Machine Federation

In production, every participant runs its own SuperNode on its own machine (or sandbox/microVM) with TLS, SuperNode public-key authentication, and a client-owned `node_config.toml`.

### Operator setup

1. Provision a CA and server TLS certificate (`ca.crt`, `server.pem`, `server.key`) with `chmod 600 server.key`.
2. Start `flower-superlink` with TLS and SuperNode auth enabled:
   ```bash
   flower-superlink \
     --ssl-ca-certfile certificates/ca.crt \
     --ssl-certfile certificates/server.pem \
     --ssl-keyfile certificates/server.key \
     --enable-supernode-auth
   ```
3. Register each participating client's ECDSA P-384 public key:
   ```bash
   flwr supernode register alice_supernode_key.pub fedlora-prod
   ```
4. Submit runs using `flwr run . fedlora-prod --stream`.

### Client setup (CLI or `fedlora-ui`)

1. Generate an ECDSA P-384 identity key pair (`0700` dir, `0600` private key):
   ```bash
   fedlora-identity --out-dir <data-dir>/keys
   ```
   Send only `supernode_key.pub` to the operator. Never share `supernode_key`.
2. Write `<data-dir>/node_config.toml` (client policy always overrides looser operator settings):
   ```toml
   data-dir = "/path/to/client-data"
   model-root = "/path/to/ACE-Step-1.5"
   allowed-backends = "acestep"
   epsilon-budget = 10.0
   min-noise-multiplier = 2.0
   max-dp-delta = 1e-5
   ```
3. Validate everything before joining:
   ```bash
   fedlora-doctor --model-root /path/to/ACE-Step-1.5 \
     --client-dir /path/to/client-data \
     --node-config /path/to/client-data/node_config.toml
   ```
4. Prepare local audio and start `flower-supernode` (keeping runtime dependency installation **disabled** and binding the local API to `127.0.0.1`):
   ```bash
   fedlora-prepare --audio-dir ~/songs --client-dir <data-dir> --model-root <model-root>
   flower-supernode \
     --superlink fl.example.org:9092 \
     --root-certificates <data-dir>/keys/ca.crt \
     --auth-supernode-private-key <data-dir>/keys/supernode_key \
     --node-config <data-dir>/node_config.toml \
     --host 127.0.0.1 --port 9094
   ```
   For untrusted operators, also pass `--trusted-entities trusted.yaml` so the SuperNode only executes signed, audited app bundles.

---

## Recovery, Portability, and Long-Run Operations

### Resuming interrupted runs
- **Server checkpoints:** `ServerApp` writes `global_adapter.safetensors` and `server_state.json` (with `model_fingerprint`, `rounds_completed`, and `adapter_sha256`) atomically via `.tmp` replacement. Pass `--run-config "resume=true"` to continue from the verified checkpoint; resume refuses mismatched model fingerprints or corrupted checksums.
- **Client state:** `PrivacyLedger`, adapter weights, and `sources.json` are written atomically; stale `.tmp` files from crashes are cleaned automatically on the next round.
- **Benchmarks & experiments:** `fedlora-benchmark` and `fedlora-experiment` skip completed `prepare`, `train`, and `eval` stages automatically on restart.

### Exporting and importing adapters & experiments
Use `fedlora-export` and `fedlora-import` for checksum-verified `.tar.gz` bundles:

```bash
# Share a DP-privatized global adapter
fedlora-export adapter --server-output-dir server_out --model-backend toy --out global.tar.gz
fedlora-import adapter --bundle global.tar.gz --dest restored/ --model-backend toy

# Personal / fused adapters require explicit opt-in because they can memorize local songs
fedlora-export adapter --client-dir clients/client-0 --kind fused \
  --model-backend toy --include-private --out fused-private.tar.gz

# Share portable experiment summaries, provenance, and plots (excludes raw audio, keys, weights)
fedlora-export experiment --exp-dir ../fedlora-exp/synthetic-eras --out exp-results.tar.gz
fedlora-import experiment --bundle exp-results.tar.gz --dest imported-exp/
```

### Resource usage and monitoring
- Between rounds, clients reclaim Python objects and empty CUDA/MPS allocator caches (`release_accelerator_memory`) to prevent VRAM fragmentation across long runs.
- Monitor per-round progress, elapsed time, clipping norms (`pre_clip_norm`), and cumulative ε locally in `<data-dir>/models/<backend>/<variant>/state/train_log.jsonl` and `<data-dir>/state/privacy_ledger.json`.
- If `pre_clip_norm` consistently sits far above or below `dp-clip-norm`, adjust `dp-clip-norm` near the median observed norm.
