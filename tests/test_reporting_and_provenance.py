"""Tests for Phase 3 reproducibility provenance, variant comparisons, trade-offs, and SVG plots."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from fedlora_music import reporting, reproducibility
from fedlora_music.benchmark import fma, runner
from fedlora_music.experiments import design, layout, sources
from fedlora_music.experiments import run as exp_run


def test_dataset_checksum_is_order_independent_and_tracks_content(tmp_path: Path) -> None:
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    a.write_bytes(b"alpha")
    b.write_bytes(b"beta")

    h1 = reproducibility.dataset_checksum([("client-0/a.wav", a), ("client-1/b.wav", b)])
    h2 = reproducibility.dataset_checksum([("client-1/b.wav", b), ("client-0/a.wav", a)])
    assert h1 == h2 and len(h1) == 64

    b.write_bytes(b"beta-modified")
    h3 = reproducibility.dataset_checksum([("client-0/a.wav", a), ("client-1/b.wav", b)])
    assert h3 != h1


def test_build_provenance_and_git_revision(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    rev = reproducibility.git_revision(repo_root)
    assert rev is None or len(rev) >= 7
    assert reproducibility.git_revision(tmp_path) is None

    prov = reproducibility.build_provenance(
        dataset={"kind": "fma", "subset": "small", "dataset_sha256": "abc"},
        preprocessing={"eval_fraction": 0.2},
        seeds={"partition": 7},
        model={"backend": "toy", "variant": "tiny"},
        repo_dir=tmp_path,
        created_at="2026-01-01T00:00:00+00:00",
    )
    assert prov["schema_version"] == reproducibility.PROVENANCE_SCHEMA_VERSION
    assert prov["dataset"]["subset"] == "small"
    assert prov["preprocessing"]["eval_fraction"] == 0.2
    assert prov["seeds"]["partition"] == 7
    assert prov["model"]["backend"] == "toy"


def test_variant_comparison_and_privacy_utility_tradeoff() -> None:
    rows = [
        {
            "sigma": None,
            "epsilon": 0.0,
            "variant": "base",
            "heldout_loss": 2.0,
            "kad_to_reference": 0.50,
            "personalization_gap": 0.0,
            "personalization_top1": 0.25,
            "copy_rate": 0.0,
        },
        {
            "sigma": 8.0,
            "epsilon": 3.0,
            "variant": "global",
            "heldout_loss": 1.9,
            "kad_to_reference": 0.45,
            "personalization_gap": 0.05,
            "personalization_top1": 0.5,
            "copy_rate": 0.01,
        },
        {
            "sigma": 8.0,
            "epsilon": 3.0,
            "variant": "personal",
            "heldout_loss": 1.7,
            "kad_to_reference": 0.35,
            "personalization_gap": 0.15,
            "personalization_top1": 0.75,
            "copy_rate": 0.04,
        },
        {
            "sigma": 8.0,
            "epsilon": 3.0,
            "variant": "fused",
            "heldout_loss": 1.6,
            "kad_to_reference": 0.30,
            "personalization_gap": 0.20,
            "personalization_top1": 1.0,
            "copy_rate": 0.03,
        },
        {
            "sigma": 2.0,
            "epsilon": 12.0,
            "variant": "global",
            "heldout_loss": 1.75,
            "kad_to_reference": 0.40,
            "personalization_gap": 0.08,
            "personalization_top1": 0.5,
            "copy_rate": 0.02,
        },
        {
            "sigma": 2.0,
            "epsilon": 12.0,
            "variant": "fused",
            "heldout_loss": 1.5,
            "kad_to_reference": 0.25,
            "personalization_gap": 0.25,
            "personalization_top1": 1.0,
            "copy_rate": 0.05,
        },
    ]

    cmp = reporting.variant_comparison(rows)
    by_name = {v["variant"]: v for v in cmp["variants"]}
    assert [v["variant"] for v in cmp["variants"]] == ["base", "global", "personal", "fused"]
    assert math.isclose(by_name["fused"]["delta_heldout_loss_vs_base"], -0.45)
    assert cmp["best_by_metric"]["heldout_loss"] == "fused"
    assert cmp["best_by_metric"]["personalization_gap"] == "fused"

    tradeoff = reporting.privacy_utility_tradeoff(rows)
    # Ordered from strictest (eps=3.0) to loosest (eps=12.0).
    assert [t["epsilon"] for t in tradeoff] == [3.0, 3.0, 3.0, 12.0, 12.0]
    assert math.isclose(tradeoff[0]["loss_reduction_vs_base"], 0.1)
    assert math.isclose(tradeoff[0]["loss_reduction_per_epsilon"], 0.1 / 3.0)

    cmp_md = reporting.render_variant_comparison_md(cmp)
    trade_md = reporting.render_privacy_utility_md(tradeoff)
    assert "Model variant comparison" in cmp_md and "**fused**" in cmp_md
    assert "Privacy-budget vs utility trade-off" in trade_md


def test_svg_plots_are_valid_xml_and_handle_empty_and_kad_fallback(tmp_path: Path) -> None:
    assert reporting.render_privacy_utility_svg([]) is None
    assert reporting.render_variant_comparison_svg({"variants": []}) is None

    # Only KAD available (heldout_loss is None): write_plots falls back to kad_to_reference.
    rows = [
        {
            "sigma": None,
            "epsilon": 0.0,
            "model": "base",
            "heldout_loss": None,
            "kad_to_reference": 0.5,
        },
        {
            "sigma": 4.0,
            "epsilon": 5.0,
            "model": "global",
            "heldout_loss": None,
            "kad_to_reference": 0.4,
        },
        {
            "sigma": 2.0,
            "epsilon": 10.0,
            "model": "fused",
            "heldout_loss": None,
            "kad_to_reference": 0.3,
        },
    ]
    cmp = reporting.variant_comparison(rows)
    written = reporting.write_plots(rows, cmp, tmp_path / "plots", title_prefix="demo")
    assert set(written.keys()) == {"privacy_utility", "variant_comparison"}

    for rel in written.values():
        svg_text = (tmp_path / rel).read_text(encoding="utf-8")
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        assert "kad_to_reference" in svg_text


def test_experiment_report_writes_summary_json_provenance_and_plots(tmp_path: Path) -> None:
    synth = tmp_path / "synth"
    sources.synthesize(synth, genres=2, per_genre=6, seconds=0.25)
    exp = design.Experiment.from_dict(
        {
            "name": "mini",
            "tracks_per_client": 4,
            "eval_fraction": 0.5,
            "seed": 3,
            "source": {"kind": "folders", "root": str(synth)},
            "clients": [
                {"name": "c0", "genres": ["drone"], "vintage": "shellac-1920s"},
                {"name": "c1", "genres": ["pulse"], "vintage": "clean"},
            ],
        }
    )
    vdir = tmp_path / "exp" / "mini" / "base"
    clients = design.assign(sources.from_folders(synth), exp)
    part_path = layout.write_clients(clients, exp, vdir, "base")

    part = json.loads(part_path.read_text(encoding="utf-8"))
    assert part["provenance"]["dataset"]["track_count"] == 8
    assert len(part["provenance"]["dataset"]["dataset_sha256"]) == 64

    # Seed minimal results.csv so report() builds comparisons, trade-offs, plots, and summary.json.
    (vdir / "results.csv").write_text(
        "sigma,epsilon,variant,heldout_loss,kad_to_reference,prompt_adherence,"
        "diversity,personalization_gap,personalization_top1,copy_rate\n"
        ",0.0,base,2.0,,,,,,\n"
        "4.0,3.2,global,1.9,,,,,,\n"
        "4.0,3.2,personal,1.8,,,,,,\n"
        "4.0,3.2,fused,1.7,,,,,,\n",
        encoding="utf-8",
    )
    report_path = exp_run.report(tmp_path / "exp" / "mini")
    md = report_path.read_text(encoding="utf-8")
    assert "## Model variant comparison" in md
    assert "## Privacy-budget vs utility trade-off" in md
    assert "## Provenance" in md
    assert "plots/privacy_utility.svg" in md

    summary = json.loads((tmp_path / "exp" / "mini" / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == 1
    assert summary["variant_comparison"]["best_by_metric"]["heldout_loss"] == "fused"
    assert len(summary["privacy_utility_tradeoff"]) == 3
    assert "base" in summary["provenance"]
    assert (tmp_path / "exp" / "mini" / "plots" / "privacy_utility.svg").is_file()
    assert (tmp_path / "exp" / "mini" / "plots" / "variant_comparison.svg").is_file()


def test_benchmark_stage_report_writes_results_json_and_plots(tmp_path: Path) -> None:
    bench_dir = tmp_path / "bench"
    bench_dir.mkdir()
    (bench_dir / "partition.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "dataset": {"kind": "fma", "subset": "small", "dataset_sha256": "0" * 64},
                    "preprocessing": {"eval_fraction": 0.2},
                    "seeds": {"partition": 0},
                },
                "clients": [{"name": "client-0"}, {"name": "client-1"}],
            }
        ),
        encoding="utf-8",
    )
    for sigma, base_loss, delta in ((4.0, 2.0, 0.2), (2.0, 2.0, 0.3)):
        for client in ("client-0", "client-1"):
            eval_dir = bench_dir / "runs" / runner.sigma_label(sigma) / "eval" / client
            eval_dir.mkdir(parents=True)
            variants = {
                "global": {"heldout_loss": base_loss - delta * 0.5},
                "personal": {"heldout_loss": base_loss - delta * 0.8},
                "fused": {"heldout_loss": base_loss - delta},
            }
            if sigma == 4.0:
                variants["base"] = {"heldout_loss": base_loss}
            (eval_dir / "report.json").write_text(
                json.dumps({"variants": variants}), encoding="utf-8"
            )

    ns = type(
        "Args",
        (),
        {
            "bench_dir": bench_dir,
            "sigmas": [4.0, 2.0],
            "rounds": 2,
            "variants": ["base", "global", "personal", "fused"],
            "samples_per_prompt": 1,
            "duration": 1.0,
            "no_embeddings": True,
        },
    )()
    runner.stage_report(ns, ["client-0", "client-1"], delta=1e-5)

    res_json = json.loads((bench_dir / "results.json").read_text(encoding="utf-8"))
    assert res_json["schema_version"] == 1
    assert res_json["provenance"]["dataset"]["subset"] == "small"
    assert res_json["variant_comparison"]["best_by_metric"]["heldout_loss"] == "fused"
    assert len(res_json["privacy_utility_tradeoff"]) == 6
    assert (bench_dir / "plots" / "privacy_utility.svg").is_file()
    assert (bench_dir / "plots" / "variant_comparison.svg").is_file()
    md = (bench_dir / "results.md").read_text(encoding="utf-8")
    assert "## Model variant comparison" in md
    assert "## Privacy-budget vs utility trade-off" in md


def test_fma_write_partition_includes_provenance_checksums(tmp_path: Path) -> None:
    audio_dir = tmp_path / "fma_small"
    meta_dir = tmp_path / "fma_metadata"
    meta_dir.mkdir()
    (meta_dir / "tracks.csv").write_text("h1\nh2\nh3\n", encoding="utf-8")
    (meta_dir / "genres.csv").write_text("genre_id,title\n1,Rock\n", encoding="utf-8")
    for tid in (1, 2, 3, 4):
        p = fma.audio_path(audio_dir, tid)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"mp3-{tid}".encode())
    tracks = [
        fma.FmaTrack(
            track_id=tid,
            artist_id=1,
            artist="A",
            genre_top="Rock",
            genres=("Rock",),
            subset="small",
        )
        for tid in (1, 2, 3, 4)
    ]
    splits = [fma.ClientSplit("client-0", "Rock", tracks[:3], tracks[3:])]
    summary_path = fma.write_partition(
        splits,
        audio_dir,
        tmp_path / "out",
        metadata_dir=meta_dir,
        subset="small",
        group_by="genre",
        tracks_per_client=4,
        eval_fraction=0.25,
        seed=42,
    )
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    prov = payload["provenance"]
    assert prov["dataset"]["subset"] == "small"
    assert prov["dataset"]["track_count"] == 4
    assert len(prov["dataset"]["dataset_sha256"]) == 64
    assert set(prov["dataset"]["metadata_sha256"].keys()) == {"tracks.csv", "genres.csv"}
    assert prov["seeds"]["partition"] == 42
