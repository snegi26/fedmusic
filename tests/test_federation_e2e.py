"""End-to-end client/server federation rounds and client identity key tests."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import make_songs
from flwr.app import Context, Message, RecordDict
from flwr.serverapp import Grid
from flwr.supercore.task_identity import TaskIdentity
from safetensors.torch import load_file

from fedlora_music import client_app, identity, prepare, server_app
from fedlora_music.adapters import GLOBAL, PERSONAL, is_param_of
from fedlora_music.client_app import ERR_BUDGET_EXHAUSTED
from fedlora_music.privacy import epsilon_after
from fedlora_music.store import ClientStore


class _InProcessGrid(Grid):
    """Minimal in-process Flower Grid dispatching messages directly to ``client_app.train``."""

    def __init__(
        self,
        run_config: dict[str, Any],
        node_configs: dict[int, dict[str, Any]],
    ) -> None:
        self._run_config = run_config
        self._node_configs = node_configs
        self._run: Any = None
        self._pending: dict[str, Message] = {}
        self.replies_by_round: list[list[Message]] = []

    def set_run(self, run: Any) -> None:
        self._run = run

    @property
    def run(self) -> Any:
        return self._run

    def create_message(
        self,
        content: RecordDict,
        message_type: str,
        dst_node_id: int,
        group_id: str,
        ttl: float | None = None,
    ) -> Message:
        return Message(
            content=content,
            dst_node_id=dst_node_id,
            message_type=message_type,
            group_id=group_id,
            ttl=ttl,
        )

    def get_node_ids(self) -> Iterable[int]:
        return list(self._node_configs.keys())

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        msg_list = list(messages)
        if not msg_list:
            return []
        ids: list[str] = []
        round_replies: list[Message] = []
        for idx, msg in enumerate(msg_list):
            mid = msg.metadata.message_id or f"msg-{len(self.replies_by_round)}-{idx}"
            msg.metadata._message_id = mid
            node_id = msg.metadata.dst_node_id
            ctx = Context(
                run_id=1,
                node_id=node_id,
                node_config=self._node_configs[node_id],
                state=RecordDict(),
                run_config=self._run_config,
            )
            reply = client_app.train(msg, ctx)
            self._pending[mid] = reply
            round_replies.append(reply)
            ids.append(mid)
        self.replies_by_round.append(round_replies)
        return ids

    def pull_messages(
        self,
        reply_to_message_ids: Iterable[str] | None = None,
        *,
        message_ids: Iterable[str] | None = None,
    ) -> Iterable[Message]:
        requested = reply_to_message_ids if reply_to_message_ids is not None else message_ids
        if requested is None:
            out = list(self._pending.values())
            self._pending.clear()
            return out
        return [self._pending.pop(mid) for mid in requested if mid in self._pending]

    def send_and_receive(
        self,
        messages: Iterable[Message],
        *,
        timeout: float | None = None,
    ) -> Iterable[Message]:
        ids = list(self.push_messages(messages))
        return list(self.pull_messages(ids))


def _prepare_clients(tmp_path: Path, count: int) -> None:
    for i in range(count):
        songs = make_songs(tmp_path / f"songs-{i}", n=3)
        client = tmp_path / "clients" / f"client-{i}"
        rc = prepare.main(
            [
                "--audio-dir",
                str(songs),
                "--client-dir",
                str(client),
                "--model-backend",
                "toy",
            ]
        )
        assert rc == 0


def test_server_and_clients_complete_multi_round_federation(
    monkeypatch: pytest.MonkeyPatch, run_config: dict[str, Any], tmp_path: Path
) -> None:
    for attr in ("_task_id", "_run_id", "_node_id"):
        monkeypatch.setattr(TaskIdentity, attr, 1)

    _prepare_clients(tmp_path, count=2)
    rc = {
        **run_config,
        "num-server-rounds": 3,
        "min-train-nodes": 2,
        "min-available-nodes": 2,
        "dp-noise-multiplier": 4.0,
        "dp-epsilon-budget": 20.0,
    }
    initial = server_app.initial_global_adapter(
        server_app.FedLoRAConfig.from_run_config(rc)
    ).to_torch_state_dict()

    grid = _InProcessGrid(rc, {10: {"partition-id": 0}, 20: {"partition-id": 1}})
    server_ctx = Context(run_id=1, node_id=0, node_config={}, state=RecordDict(), run_config=rc)
    server_app.main(grid, server_ctx)

    assert len(grid.replies_by_round) == 3
    assert all(not r.has_error() for rnd in grid.replies_by_round for r in rnd)

    # Server saved global-only adapter with shared A unchanged and B updated.
    out_file = tmp_path / "server_out" / "global_adapter.safetensors"
    assert out_file.is_file()
    final_global = load_file(str(out_file))
    assert final_global and all(is_param_of(k, GLOBAL) for k in final_global)
    assert not any(is_param_of(k, PERSONAL) for k in final_global)
    for k, tensor in final_global.items():
        if ".lora_A." in k:
            assert torch.equal(tensor, initial[k])
        elif ".lora_B." in k:
            assert not torch.equal(tensor, initial[k])

    # Every client persisted 3 rounds in ledger, train_log, personal adapter, and fused export.
    for pid in (0, 1):
        store = ClientStore.for_partition(tmp_path / "clients", pid)
        ledger = json.loads(store.ledger_path.read_text(encoding="utf-8"))
        assert ledger["noise_multipliers"] == [4.0, 4.0, 4.0]
        local = store.model("toy/tiny")
        assert local.personal_adapter_path.is_file()
        assert (local.fused_adapter_dir / "adapter_config.json").is_file()
        log_lines = [json.loads(line) for line in local.log_path.read_text().splitlines()]
        assert [row["round"] for row in log_lines] == [1, 2, 3]


def test_federation_handles_mid_run_budget_exhaustion_per_client(
    monkeypatch: pytest.MonkeyPatch, run_config: dict[str, Any], tmp_path: Path
) -> None:
    for attr in ("_task_id", "_run_id", "_node_id"):
        monkeypatch.setattr(TaskIdentity, attr, 1)

    _prepare_clients(tmp_path, count=2)
    sigma, delta = 4.0, 1e-5
    # Allow client-0 exactly 1 round, refuse round 2; client-1 allows all rounds.
    one_round_budget = (epsilon_after(1, sigma, delta) + epsilon_after(2, sigma, delta)) / 2.0

    rc = {
        **run_config,
        "num-server-rounds": 2,
        "min-train-nodes": 2,
        "min-available-nodes": 2,
        "dp-noise-multiplier": sigma,
        "dp-delta": delta,
        "dp-epsilon-budget": 50.0,
    }
    grid = _InProcessGrid(
        rc,
        {
            10: {"partition-id": 0, "epsilon-budget": one_round_budget},
            20: {"partition-id": 1, "epsilon-budget": 50.0},
        },
    )
    server_ctx = Context(run_id=1, node_id=0, node_config={}, state=RecordDict(), run_config=rc)
    server_app.main(grid, server_ctx)

    # Round 1: both succeed. Round 2: client-0 refuses with ERR_BUDGET_EXHAUSTED.
    assert [r.has_error() for r in grid.replies_by_round[0]] == [False, False]
    r2_errors = [r.error.code for r in grid.replies_by_round[1] if r.has_error()]
    assert r2_errors == [ERR_BUDGET_EXHAUSTED]

    ledger0 = json.loads(ClientStore.for_partition(tmp_path / "clients", 0).ledger_path.read_text())
    ledger1 = json.loads(ClientStore.for_partition(tmp_path / "clients", 1).ledger_path.read_text())
    assert len(ledger0["noise_multipliers"]) == 1
    assert len(ledger1["noise_multipliers"]) == 2


def test_identity_key_generation_permissions_and_idempotence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys_dir = tmp_path / "keys"
    priv, pub = identity.ensure_identity(keys_dir)
    assert priv.is_file()
    assert (keys_dir / f"{identity.KEY_NAME}.pub").is_file()
    assert pub.startswith("ecdsa-sha2-nistp384 ")

    if os.name == "posix":
        assert stat.S_IMODE(priv.stat().st_mode) == 0o600
        assert stat.S_IMODE(keys_dir.stat().st_mode) == 0o700

    # Calling again returns the exact same key pair without overwriting.
    priv2, pub2 = identity.ensure_identity(keys_dir)
    assert priv2 == priv and pub2 == pub

    # CLI prints the public key and exits 0.
    assert identity.main(["--out-dir", str(keys_dir)]) == 0
    assert capsys.readouterr().out.strip() == pub
