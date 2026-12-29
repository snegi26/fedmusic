"""Flower ServerApp: FedAvg over the DP-noised global adapter only.

The server never receives data, sample counts, losses, or personal adapters, and it
cannot remove client-side noise. It holds only the shared ``global`` adapter, and
sends the base model's fingerprint so clients with other weights refuse to train.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from safetensors.torch import load_file, save_file

from fedlora_music.adapters import GLOBAL, adapter_state
from fedlora_music.aggregation import aggregate_state_dicts, validate_aggregation_config
from fedlora_music.backends import get_backend
from fedlora_music.client_app import DP_WEIGHT_KEY, FINGERPRINT_KEY
from fedlora_music.config import FedLoRAConfig
from fedlora_music.model import load_base_with_adapters, release_accelerator_memory
from fedlora_music.reproducibility import file_sha256
from fedlora_music.security import verify_file_sha256

logger = logging.getLogger(__name__)

app = ServerApp()

GLOBAL_ADAPTER_FILE = "global_adapter.safetensors"
SERVER_STATE_FILE = "server_state.json"


class RobustFedAvg(FedAvg):
    """FedAvg extended with Byzantine-robust coordinate-wise median / trimmed-mean aggregation."""

    def __init__(
        self,
        *args: Any,
        aggregation_method: str = "mean",
        trim_ratio: float = 0.2,
        **kwargs: Any,
    ) -> None:
        validate_aggregation_config(aggregation_method, trim_ratio)
        super().__init__(*args, **kwargs)
        self.aggregation_method = aggregation_method
        self.trim_ratio = trim_ratio

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        if self.aggregation_method == "mean":
            return super().aggregate_train(server_round, replies)
        valid_replies, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid_replies:
            return None, None
        reply_contents = [msg.content for msg in valid_replies]
        states = [
            next(iter(content.array_records.values())).to_torch_state_dict()
            for content in reply_contents
        ]
        agg = aggregate_state_dicts(
            states,
            method=self.aggregation_method,
            trim_ratio=self.trim_ratio,
        )
        metrics = self.train_metrics_aggr_fn(reply_contents, self.weighted_by_key)
        return ArrayRecord(torch_state_dict=agg), metrics


def initial_global_adapter(cfg: FedLoRAConfig) -> ArrayRecord:
    """Build the shared initial adapter (seeded A, zero B) from the public base model.

    Loads on CPU once to discover module shapes; this also fixes the shared random
    ``A`` matrices used by FFA-LoRA. Clients receive ``A`` in this record, so they
    never need to reproduce the random draw themselves.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        model = load_base_with_adapters(cfg.model, torch.device("cpu"), "fp32")
    state = adapter_state(model, GLOBAL)
    del model
    release_accelerator_memory()
    return ArrayRecord(torch_state_dict=state)


def _load_resume_checkpoint(
    output_dir: Path, expected_fingerprint: str
) -> tuple[ArrayRecord, int] | None:
    """Load saved global adapter for resume, verifying model fingerprint and checksum."""
    adapter_path = output_dir / GLOBAL_ADAPTER_FILE
    if not adapter_path.is_file():
        return None
    state_path = output_dir / SERVER_STATE_FILE
    prior_rounds = 0
    if state_path.is_file():
        meta = json.loads(state_path.read_text(encoding="utf-8"))
        saved_fp = meta.get("model_fingerprint")
        if saved_fp and saved_fp != expected_fingerprint:
            raise ValueError(
                f"cannot resume from {adapter_path}: checkpoint fingerprint {saved_fp!r} "
                f"does not match current model fingerprint {expected_fingerprint!r}"
            )
        saved_sha = meta.get("adapter_sha256")
        if saved_sha:
            verify_file_sha256(adapter_path, str(saved_sha))
        prior_rounds = int(meta.get("rounds_completed", 0))
    state = load_file(str(adapter_path))
    logger.info("Resuming global adapter from %s (prior rounds: %d)", adapter_path, prior_rounds)
    return ArrayRecord(torch_state_dict=state), prior_rounds


@app.main()
def main(grid: Grid, context: Context) -> None:
    t0 = time.monotonic()
    cfg = FedLoRAConfig.from_run_config(context.run_config)
    backend = get_backend(cfg.model)
    fp = backend.fingerprint()
    logger.info("Model: %s (weights license: %s)", backend.key, backend.weights_license)

    prior_rounds = 0
    resumed = _load_resume_checkpoint(cfg.server_output_dir, fp) if cfg.resume else None
    if resumed is not None:
        initial_arrays, prior_rounds = resumed
    else:
        initial_arrays = initial_global_adapter(cfg)

    strategy = RobustFedAvg(
        fraction_train=cfg.fraction_train,
        fraction_evaluate=0.0,  # evaluation happens locally, by ear, on each client
        min_train_nodes=cfg.min_train_nodes,
        min_available_nodes=cfg.min_available_nodes,
        weighted_by_key=DP_WEIGHT_KEY,
        aggregation_method=cfg.aggregation_method,
        trim_ratio=cfg.aggregation_trim_ratio,
    )
    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        num_rounds=cfg.num_server_rounds,
        train_config=ConfigRecord({FINGERPRINT_KEY: fp}),
    )

    cfg.server_output_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.server_output_dir / GLOBAL_ADAPTER_FILE
    tmp = out.with_suffix(".tmp")
    state = {k: v.contiguous() for k, v in result.arrays.to_torch_state_dict().items()}
    save_file(state, str(tmp))
    tmp.replace(out)

    state_meta = {
        "schema_version": 1,
        "model_key": backend.key,
        "model_fingerprint": fp,
        "aggregation_method": cfg.aggregation_method,
        "rounds_completed": prior_rounds + cfg.num_server_rounds,
        "adapter_sha256": file_sha256(out),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    meta_path = cfg.server_output_dir / SERVER_STATE_FILE
    meta_tmp = meta_path.with_suffix(".tmp")
    meta_tmp.write_text(json.dumps(state_meta, indent=2), encoding="utf-8")
    meta_tmp.replace(meta_path)

    logger.info(
        "Saved final global adapter to %s (%d total rounds, method=%s, %.1fs)",
        out,
        state_meta["rounds_completed"],
        cfg.aggregation_method,
        time.monotonic() - t0,
    )
