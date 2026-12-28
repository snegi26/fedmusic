# synthetic-eras

## Benchmark (style, CLAP)

| setting | model | sigma | epsilon | personalization_gap | personalization_top1 | kad_to_reference | heldout_loss |
|---|---|---|---|---|---|---|---|
| mix-0 | base | - | 0 | - | - | - | 2.211 |
| mix-0 | global | 2 | 7.077 | - | - | - | 2.171 |
| mix-0 | personal | 2 | 7.077 | - | - | - | 2.204 |
| mix-0 | fused | 2 | 7.077 | - | - | - | 2.163 |
| mix-0 | global | 4 | 3.189 | - | - | - | 2.203 |
| mix-0 | personal | 4 | 3.189 | - | - | - | 2.204 |
| mix-0 | fused | 4 | 3.189 | - | - | - | 2.197 |
| mix-0 | global | 8 | 1.478 | - | - | - | 2.355 |
| mix-0 | personal | 8 | 1.478 | - | - | - | 2.206 |
| mix-0 | fused | 8 | 1.478 | - | - | - | 2.341 |
| mix-1 | base | - | 0 | - | - | - | 2.211 |
| mix-1 | global | 2 | 7.077 | - | - | - | 2.228 |
| mix-1 | personal | 2 | 7.077 | - | - | - | 2.205 |
| mix-1 | fused | 2 | 7.077 | - | - | - | 2.222 |
| mix-1 | global | 4 | 3.189 | - | - | - | 2.228 |
| mix-1 | personal | 4 | 3.189 | - | - | - | 2.205 |
| mix-1 | fused | 4 | 3.189 | - | - | - | 2.221 |
| mix-1 | global | 8 | 1.478 | - | - | - | 2.221 |
| mix-1 | personal | 8 | 1.478 | - | - | - | 2.202 |
| mix-1 | fused | 8 | 1.478 | - | - | - | 2.21 |

## Model variant comparison (base vs global vs personal vs fused)

| variant | role | heldout_loss | Δ loss vs base | kad_to_reference | personalization_gap | copy_rate |
|---|---|---|---|---|---|---|
| base | Base (no adaptation) | 2.211 | 0 | - | - | - |
| global | Global (federated shared) | 2.234 | +0.02336 | - | - | - |
| personal | Personal (local-only) | 2.204 | -0.006872 | - | - | - |
| fused | Fused (global + personal) | 2.226 | +0.01447 | - | - | - |

Best adapted variant: `heldout_loss` → **personal**.

## Privacy-budget vs utility trade-off

Ordered from strictest (lowest ε / highest σ) to loosest privacy budget. Positive `loss_reduction_vs_base` means lower held-out loss than `base`.

| sigma | epsilon | variant | heldout_loss | loss_reduction_vs_base | reduction / ε | personalization_gap | copy_rate |
|---|---|---|---|---|---|---|---|
| 8 | 1.478 | global | 2.288 | -0.07723 | -0.05225 | - | - |
| 8 | 1.478 | personal | 2.204 | +0.007081 | +0.004791 | - | - |
| 8 | 1.478 | fused | 2.275 | -0.06428 | -0.04349 | - | - |
| 4 | 3.189 | global | 2.216 | -0.004405 | -0.001381 | - | - |
| 4 | 3.189 | personal | 2.204 | +0.00696 | +0.002183 | - | - |
| 4 | 3.189 | fused | 2.209 | +0.002127 | +0.0006669 | - | - |
| 2 | 7.077 | global | 2.2 | +0.01156 | +0.001634 | - | - |
| 2 | 7.077 | personal | 2.205 | +0.006573 | +0.0009288 | - | - |
| 2 | 7.077 | fused | 2.192 | +0.01875 | +0.002649 | - | - |

## Plots

![privacy_utility](plots/privacy_utility.svg)

![variant_comparison](plots/variant_comparison.svg)


## Era signature of generated audio

Distance of each client's generations to its own held-out songs' sound (bandwidth, noise, crackle, stereo) vs other clients'. Gap > 0: the model reproduces the client's own era/medium.

| setting | sigma | model | era distance (own) | era gap | clients with gap > 0 |
|---|---|---|---|---|---|
| mix-0 | 2 | base | 2.983 | -0.008 | 3/4 |
| mix-0 | 2 | fused | 2.986 | -0.008 | 3/4 |
| mix-0 | 2 | global | 2.987 | -0.008 | 3/4 |
| mix-0 | 2 | personal | 2.984 | -0.008 | 3/4 |
| mix-0 | 4 | fused | 2.984 | -0.007 | 3/4 |
| mix-0 | 4 | global | 2.984 | -0.007 | 3/4 |
| mix-0 | 4 | personal | 2.984 | -0.007 | 3/4 |
| mix-0 | 8 | fused | 2.991 | -0.006 | 3/4 |
| mix-0 | 8 | global | 2.988 | -0.006 | 3/4 |
| mix-0 | 8 | personal | 2.983 | -0.007 | 3/4 |
| mix-1 | 2 | base | 2.983 | -0.008 | 3/4 |
| mix-1 | 2 | fused | 2.986 | -0.007 | 3/4 |
| mix-1 | 2 | global | 2.986 | -0.007 | 3/4 |
| mix-1 | 2 | personal | 2.982 | -0.008 | 3/4 |
| mix-1 | 4 | fused | 2.985 | -0.006 | 3/4 |
| mix-1 | 4 | global | 2.983 | -0.007 | 3/4 |
| mix-1 | 4 | personal | 2.984 | -0.007 | 3/4 |
| mix-1 | 8 | fused | 2.989 | -0.006 | 3/4 |
| mix-1 | 8 | global | 2.988 | -0.006 | 3/4 |
| mix-1 | 8 | personal | 2.981 | -0.008 | 3/4 |

## Provenance

| setting | dataset | tracks | dataset SHA-256 (prefix) | seed |
|---|---|---|---|---|
| mix-0 | folders | 32 | `5ce6cbfc4d24` | 0 |
| mix-1 | folders | 32 | `3f528db4be3b` | 0 |
