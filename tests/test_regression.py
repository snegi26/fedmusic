"""Deterministic regression tests for evaluation, FMA partitioning, benchmarks, and experiments."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import make_songs

from fedlora_music import evaluate, prepare, trainer
from fedlora_music.backends.toy import ToyBackend
from fedlora_music.benchmark import fma, runner
from fedlora_music.config import AdapterSpec, ModelSpec, TrainSpec
from fedlora_music.experiments import design as exp_design
from fedlora_music.experiments import run as exp_run
from fedlora_music.model import Runtime, load_base_with_adapters
from fedlora_music.store import ClientStore


def _write_fake_fma(
    root: Path, genres: tuple[str, ...] = ("Rock", "Jazz"), per_genre: int = 6
) -> tuple[Path, Path]:
    meta = root / "fma_metadata"
    audio = root / "fma_small"
    meta.mkdir(parents=True, exist_ok=True)
    tid = 1
    rows = []
    for gid, g in enumerate(genres, start=1):
        for i in range(per_genre):
            subdir = audio / f"{tid:06d}"[:3]
            subdir.mkdir(parents=True, exist_ok=True)
            (subdir / f"{tid:06d}.mp3").write_bytes(f"{g}-{i}".encode())
            rows.append(
                (
                    tid,
                    100 + gid,
                    f"Artist-{g}-{i % 2}",
                    "training",
                    "small",
                    g,
                    f"[{gid}]",
                    f"Track {tid}",
                )
            )
            tid += 1

    # FMA tracks.csv has a 3-row multi-index header; genres.csv maps genre IDs to titles.
    with (meta / "genres.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["genre_id", "#tracks", "parent", "title", "top_level"])
        for idx, g in enumerate(genres, start=1):
            w.writerow([idx, per_genre, 0, g, idx])

    with (meta / "tracks.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["", "artist", "artist", "set", "set", "track", "track", "track"])
        w.writerow(["", "id", "name", "split", "subset", "genre_top", "genres", "title"])
        w.writerow(["track_id", "", "", "", "", "", "", ""])
        for row in rows:
            w.writerow(row)
    return meta, audio


def test_eval_cli_is_bit_deterministic_with_fixed_seed(
    monkeypatch: pytest.MonkeyPatch, run_config: dict[str, Any], tmp_path: Path
) -> None:
    from flwr.app import ConfigRecord, Context, Message, RecordDict
    from flwr.supercore.task_identity import TaskIdentity

    from fedlora_music import client_app, server_app
    from fedlora_music.client_app import FINGERPRINT_KEY
    from fedlora_music.config import FedLoRAConfig

    for attr in ("_task_id", "_run_id", "_node_id"):
        monkeypatch.setattr(TaskIdentity, attr, 1)

    train_songs = make_songs(tmp_path / "train", n=3)
    eval_songs = make_songs(tmp_path / "eval", n=2)
    client = tmp_path / "clients" / "client-0"

    assert (
        prepare.main(
            ["--audio-dir", str(train_songs), "--client-dir", str(client), "--model-backend", "toy"]
        )
        == 0
    )
    assert (
        prepare.main(
            [
                "--audio-dir",
                str(eval_songs),
                "--split",
                "eval",
                "--client-dir",
                str(client),
                "--model-backend",
                "toy",
            ]
        )
        == 0
    )

    # Use pyproject.toml's default adapter ranks so evaluate.main loads matching shapes.
    eval_rc = {
        **run_config,
        "global-rank": 16,
        "global-alpha": 16,
        "personal-rank": 8,
        "personal-alpha": 8,
    }
    cfg = FedLoRAConfig.from_run_config(eval_rc)
    arrays = server_app.initial_global_adapter(cfg)
    msg = Message(
        content=RecordDict(
            {
                "arrays": arrays,
                "config": ConfigRecord(
                    {"server-round": 1, FINGERPRINT_KEY: ToyBackend(cfg.model).fingerprint()}
                ),
            }
        ),
        dst_node_id=1,
        message_type="train",
    )
    ctx = Context(
        run_id=1, node_id=1, node_config={"partition-id": 0}, state=RecordDict(), run_config=eval_rc
    )
    assert not client_app.train(msg, ctx).has_error()

    out1, out2 = tmp_path / "rep1", tmp_path / "rep2"
    for out in (out1, out2):
        rc = evaluate.main(
            [
                "--model-backend",
                "toy",
                "--client-dir",
                str(client),
                "--skip-generation",
                "--seed",
                "123",
                "--out-dir",
                str(out),
            ]
        )
        assert rc == 0

    r1 = json.loads((out1 / "report.json").read_text(encoding="utf-8"))
    r2 = json.loads((out2 / "report.json").read_text(encoding="utf-8"))
    assert r1["variants"] == r2["variants"]
    assert set(r1["variants"].keys()) == {"base", "global", "personal", "fused"}
    assert all(math.isfinite(v["heldout_loss"]) for v in r1["variants"].values())


def test_trainer_skips_non_finite_losses_cleanly() -> None:
    adapters = AdapterSpec(("q_proj", "k_proj", "v_proj", "o_proj"), 4, 4, 2, 2, 0.0, True)
    spec = ModelSpec(backend="toy", root=None, variant="", adapters=adapters)
    model = load_base_with_adapters(spec, torch.device("cpu"), "fp32")

    class _NaNBackend(ToyBackend):
        def loss(
            self, rt: Runtime, batch: dict[str, Any], *, train: bool, cfg_ratio: float
        ) -> torch.Tensor:
            return torch.tensor(float("nan"), requires_grad=True)

    rt = Runtime(
        backend=_NaNBackend(spec), model=model, device=torch.device("cpu"), dtype=torch.float32
    )
    loader = [{"x": torch.zeros(1, 16), "y": torch.zeros(1, 16)}]
    train_spec = TrainSpec(
        local_steps=2, batch_size=1, lr_global=1e-3, lr_personal=1e-3, grad_clip=1.0, cfg_ratio=0.0
    )
    out = trainer.train_local(rt, loader, train_spec)
    assert math.isnan(out)


def test_fma_partition_cli_is_deterministic_regression(tmp_path: Path) -> None:
    meta, audio = _write_fake_fma(tmp_path / "fma", genres=("Rock", "Jazz"), per_genre=6)
    out1, out2 = tmp_path / "bench1", tmp_path / "bench2"

    for out in (out1, out2):
        rc = fma.main(
            [
                "--metadata-dir",
                str(meta),
                "--audio-dir",
                str(audio),
                "--out-dir",
                str(out),
                "--num-clients",
                "2",
                "--group-by",
                "genre",
                "--tracks-per-client",
                "4",
                "--eval-fraction",
                "0.25",
                "--seed",
                "7",
            ]
        )
        assert rc == 0

    p1 = json.loads((out1 / "partition.json").read_text(encoding="utf-8"))
    p2 = json.loads((out2 / "partition.json").read_text(encoding="utf-8"))
    assert p1["clients"] == p2["clients"]
    assert runner.client_names(out1) == ["client-0", "client-1"]


def test_experiment_synth_plan_and_report_regression(tmp_path: Path) -> None:
    # synthetic-eras.toml resolves root = "../synth-music" relative to --data-root.
    root1 = tmp_path / "run1"
    root2 = tmp_path / "run2"
    synth1, synth2 = root1 / "synth-music", root2 / "synth-music"
    base1, base2 = root1 / "work", root2 / "work"
    base1.mkdir(parents=True)
    base2.mkdir(parents=True)

    assert exp_run.main(["synth", "--out", str(synth1), "--per-genre", "10"]) == 0
    assert exp_run.main(["synth", "--out", str(synth2), "--per-genre", "10"]) == 0

    # Metadata CSV is byte-for-byte deterministic.
    assert (synth1 / "metadata.csv").read_bytes() == (synth2 / "metadata.csv").read_bytes()

    # Planning the shipped synthetic-eras experiment produces identical manifests.
    exp_toml = Path(__file__).resolve().parents[1] / "experiments" / "synthetic-eras.toml"
    plan1, plan2 = tmp_path / "exp1", tmp_path / "exp2"
    assert (
        exp_run.main(["plan", str(exp_toml), "--out", str(plan1), "--data-root", str(base1)]) == 0
    )
    assert (
        exp_run.main(["plan", str(exp_toml), "--out", str(plan2), "--data-root", str(base2)]) == 0
    )

    m1 = json.loads(
        (plan1 / "synthetic-eras" / "mix-0" / "partition.json").read_text(encoding="utf-8")
    )
    m2 = json.loads(
        (plan2 / "synthetic-eras" / "mix-0" / "partition.json").read_text(encoding="utf-8")
    )
    assert [c["name"] for c in m1["clients"]] == [c["name"] for c in m2["clients"]]

    def sig(items: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [(t["key"], t["genre"], t["year"], t["artist"]) for t in items]

    assert [sig(c["train"]) for c in m1["clients"]] == [sig(c["train"]) for c in m2["clients"]]
    assert [sig(c["eval"]) for c in m1["clients"]] == [sig(c["eval"]) for c in m2["clients"]]

    # Verify all shipped experiment definitions parse cleanly.
    exp_dir = Path(__file__).resolve().parents[1] / "experiments"
    for toml_path in sorted(exp_dir.glob("*.toml")):
        cfg = exp_design.Experiment.load(toml_path)
        assert cfg.name and cfg.clients


def test_client_store_sources_roundtrip(tmp_path: Path) -> None:
    store = ClientStore(tmp_path / "client-0")
    assert store.load_sources() == {}
    store.record_source("train", tmp_path / "songs")
    store.record_source("eval", tmp_path / "heldout")
    assert store.load_sources() == {
        "train": str(tmp_path / "songs"),
        "eval": str(tmp_path / "heldout"),
    }
