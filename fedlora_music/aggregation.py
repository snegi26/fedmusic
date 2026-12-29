"""Byzantine-robust aggregation primitives for FFA-LoRA global adapter updates.

Shared by both the Flower ``ServerApp`` (``RobustFedAvg``) and peer-to-peer
offline bundle merging (``fedlora_music_web.sharing``). Under FFA-LoRA:

* ``.lora_A.`` matrices are frozen and shared across all participants (checked
  for equivalence and copied verbatim).
* ``.lora_B.`` (and any other trainable global tensors) are aggregated without
  sample counts using one of:
    - ``mean``         — uniform FedAvg average
    - ``median``       — coordinate-wise median (resilient to <50% corrupted peers)
    - ``trimmed_mean`` — coordinate-wise trimmed mean dropping the lowest and
                         highest ``floor(trim_ratio * n)`` entries per coordinate
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch

AGGREGATION_METHODS: tuple[str, ...] = ("mean", "median", "trimmed_mean")


def validate_aggregation_config(method: str, trim_ratio: float = 0.2) -> None:
    """Validate aggregation method name and trim ratio."""
    if method not in AGGREGATION_METHODS:
        allowed = ", ".join(AGGREGATION_METHODS)
        raise ValueError(f"unknown aggregation method {method!r}; expected one of {allowed}")
    if not (0.0 <= trim_ratio < 0.5) or math.isnan(trim_ratio):
        raise ValueError(f"aggregation trim_ratio must be in [0, 0.5), got {trim_ratio}")


def aggregate_state_dicts(
    states: Sequence[Mapping[str, torch.Tensor]],
    *,
    method: str = "mean",
    trim_ratio: float = 0.2,
    check_frozen_a: bool = True,
) -> dict[str, torch.Tensor]:
    """Aggregate 1+ global adapter state dicts using ``mean``, ``median``, or ``trimmed_mean``."""
    validate_aggregation_config(method, trim_ratio)
    if not states:
        raise ValueError("at least one global adapter state dict is required to aggregate")

    ref = states[0]
    ref_keys = set(ref.keys())
    for idx, state in enumerate(states[1:], start=1):
        if set(state.keys()) != ref_keys:
            raise ValueError(f"peer state #{idx + 1} has mismatched adapter tensor keys")
        for key in ref_keys:
            if state[key].shape != ref[key].shape:
                raise ValueError(
                    f"peer state #{idx + 1} tensor {key!r} shape {tuple(state[key].shape)} "
                    f"!= {tuple(ref[key].shape)}"
                )
            if (
                check_frozen_a
                and ".lora_A." in key
                and not torch.allclose(state[key], ref[key], atol=1e-6)
            ):
                raise ValueError(
                    f"peer state #{idx + 1} has different shared frozen lora_A for {key!r}; "
                    "peers must share the same initial FFA-LoRA seed"
                )

    out: dict[str, torch.Tensor] = {}
    n = len(states)
    trim_k = math.floor(trim_ratio * n) if method == "trimmed_mean" else 0
    if 2 * trim_k >= n:
        trim_k = 0

    for key in sorted(ref_keys):
        ref_t = ref[key]
        if check_frozen_a and ".lora_A." in key:
            out[key] = ref_t.detach().clone().contiguous()
            continue

        if n == 1:
            out[key] = ref_t.detach().clone().contiguous()
            continue

        stacked = torch.stack([s[key].detach().to(torch.float64) for s in states], dim=0)
        if method == "mean":
            agg = stacked.mean(dim=0)
        elif method == "median":
            agg = stacked.median(dim=0).values
        else:  # trimmed_mean
            if trim_k > 0:
                sorted_vals = stacked.sort(dim=0).values
                agg = sorted_vals[trim_k : n - trim_k].mean(dim=0)
            else:
                agg = stacked.mean(dim=0)
        out[key] = agg.to(dtype=ref_t.dtype).contiguous()
    return out
