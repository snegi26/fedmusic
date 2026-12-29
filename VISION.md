# Vision, Scope, and Limitations

## Vision

Musicians and audio creators deserve generative music tools that improve through collective collaboration **without surrendering ownership of their recordings or exposing their signature musical style**.

FedMusic demonstrates and builds a practical, vendor-neutral architecture for collaborative music personalization:

1. **Local-first ownership**: Raw audio, lyrics, latent tensors, evaluation splits, and `personal` LoRA weights stay strictly on the creator's own device.
2. **Decoupled collaboration (FFA-LoRA)**: Each participant maintains two adapters—a private `personal` adapter capturing their individual timbre/style, and a shared `global` adapter learning generalizable musical structure.
3. **Client-enforced privacy**: Differential privacy clipping, calibrated Gaussian noise, privacy-ledger accounting, and backend allowlists are enforced locally (`node_config.toml`) before any weights leave the machine.
4. **Vendor neutrality**: Both the backend contract (`ModelBackend`) and the local web studio (`fedlora-web`) run across Linux, macOS, and Windows on NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, or CPU—without tying creators to a single cloud vendor or model checkpoint.

## Scope

### In Scope
- Client-level differentially private federated learning over LoRA adapters using Flower (`SuperLink` / `SuperNode`) and serverless peer-to-peer DP weight bundle exchange.
- Local inference, multi-style personal adapter management, and A/B listening comparison across `base`, `global`, `personal`, and `fused` variants.
- Reproducible evaluation harnesses (held-out loss, CLAP prompt adherence, diversity, KAD/FAD, copy-screening, and privacy-vs-utility trade-off reporting).
- Cryptographic authenticity (ECDSA P-384 node identities, signed global bundles, trusted-peer lists) and Byzantine-robust aggregation (`mean`, `median`, `trimmed_mean`).

### Out of Scope
- Hosted SaaS training infrastructure or centralized audio storage.
- Training base foundation models from scratch.
- Bypassing model-weight licenses—each backend declares its own `weights_license` and users are responsible for complying with upstream base-model terms.

## Privacy Threat Model & Experimental Limitations

Clear boundaries matter more than marketing claims. Users and researchers should keep the following limitations in mind:

1. **Client-level DP bounds statistical leakage, not every perceptual similarity**: Calibrated Gaussian DP with finite $\varepsilon$ bounds what an adversary can infer about whether a specific client participated in the shared `global` update. Very large $\varepsilon$ budgets (or repeated sharing with low $\sigma$) weaken that formal bound—always keep $\varepsilon$ budgets conservative and review the local copy-screen (`fedlora-eval`) before sharing.
2. **Local privacy ledger relies on local state integrity**: `state/privacy_ledger.json` tracks cumulative releases across models on a client directory. Deleting or moving the client directory resets the local file, which would under-count historical privacy spend.
3. **FFA-LoRA shared `lora_A` assumption**: Exact averaging over `lora_B` assumes all collaborating peers start from the same frozen `lora_A` seed and matching base-model weight fingerprint. FedMusic enforces this check automatically during both live federation and offline bundle merging.
4. **Toy backend vs. production audio models**: The built-in `toy` backend is designed for fast, deterministic CPU testing, CI, and UI walkthroughs—not musical fidelity. Real musical evaluation requires a full generative backend such as ACE-Step 1.5 with GPU acceleration.
5. **Copy-screening is an empirical safeguard, not a legal clearance**: CLAP cosine similarity screening flags near-duplicate generations against local training tracks, but does not substitute for human listening review or copyright assessment.
