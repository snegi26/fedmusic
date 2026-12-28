"""Tests for client-side DP. Run: pytest -q"""

from __future__ import annotations

import math

import torch

from fedlora_music.privacy import (
    PrivacyLedger,
    epsilon_after,
    epsilon_for,
    l2_norm,
    privatize_update,
)


def test_clip_bounds_norm_without_noise_contribution() -> None:
    delta = {"a": torch.full((10,), 3.0), "b": torch.full((5,), 4.0)}
    gen = torch.Generator().manual_seed(0)
    # tiny sigma isolates the clipping behaviour
    out, pre = privatize_update(delta, clip_norm=1.0, noise_multiplier=1e-9, generator=gen)
    assert math.isclose(pre, l2_norm(delta.values()), rel_tol=1e-6)
    assert math.isclose(l2_norm(out.values()), 1.0, rel_tol=1e-4)


def test_small_update_is_not_scaled_up() -> None:
    delta = {"a": torch.tensor([0.1, 0.0])}
    out, _ = privatize_update(
        delta, clip_norm=1.0, noise_multiplier=1e-9, generator=torch.Generator().manual_seed(0)
    )
    assert torch.allclose(out["a"], delta["a"], atol=1e-6)


def test_noise_std_matches_sigma_times_clip() -> None:
    delta = {"a": torch.zeros(200_000)}
    out, _ = privatize_update(
        delta, clip_norm=0.5, noise_multiplier=2.0, generator=torch.Generator().manual_seed(0)
    )
    assert math.isclose(out["a"].std().item(), 1.0, rel_tol=0.02)


def test_epsilon_monotone_in_rounds_and_sigma() -> None:
    e1, e10 = epsilon_after(1, 1.0, 1e-5), epsilon_after(10, 1.0, 1e-5)
    assert 0 < e1 < e10
    assert epsilon_after(10, 4.0, 1e-5) < e10
    assert epsilon_after(0, 1.0, 1e-5) == 0.0


def test_epsilon_single_release_against_closed_form_bound() -> None:
    # Gaussian mechanism, sensitivity 2C, noise sigma*C: classical bound
    # eps <= (2/sigma) * sqrt(2 ln(1.25/delta)) for eps < 1 regime (sigma large).
    sigma, delta = 20.0, 1e-5
    classical = (2.0 / sigma) * math.sqrt(2 * math.log(1.25 / delta))
    assert epsilon_after(1, sigma, delta) <= classical


def test_ledger_roundtrip_and_mixed_sigma_accounting(tmp_path) -> None:
    path = tmp_path / "ledger.json"
    ledger = PrivacyLedger.load(path)
    assert ledger.releases == 0 and ledger.epsilon(1e-5) == 0.0
    ledger.record(4.0)
    ledger.record(2.0)
    ledger.save(path)
    loaded = PrivacyLedger.load(path)
    assert loaded.noise_multipliers == [4.0, 2.0]
    assert math.isclose(loaded.epsilon(1e-5), epsilon_for([4.0, 2.0], 1e-5))
    # a noisier round costs less than a quieter one
    assert loaded.epsilon(1e-5, extra=8.0) < loaded.epsilon(1e-5, extra=1.0)


def test_zero_update_and_exact_boundary_clipping() -> None:
    zero = {"w": torch.zeros(32)}
    out_zero, pre_zero = privatize_update(
        zero, clip_norm=0.5, noise_multiplier=1e-12, generator=torch.Generator().manual_seed(0)
    )
    assert pre_zero == 0.0
    assert torch.allclose(out_zero["w"], torch.zeros(32), atol=1e-9)

    # Exact boundary norm == clip_norm should not be altered (up to tiny eps in denominator).
    exact = {"w": torch.tensor([0.6, 0.8])}
    out_exact, pre_exact = privatize_update(
        exact, clip_norm=1.0, noise_multiplier=1e-12, generator=torch.Generator().manual_seed(0)
    )
    assert math.isclose(pre_exact, 1.0, rel_tol=1e-6)
    assert torch.allclose(out_exact["w"], exact["w"], atol=1e-6)


def test_privatize_update_default_generator_produces_fresh_noise() -> None:
    delta = {"a": torch.ones(64)}
    out1, _ = privatize_update(delta, clip_norm=0.5, noise_multiplier=2.0)
    out2, _ = privatize_update(delta, clip_norm=0.5, noise_multiplier=2.0)
    assert not torch.equal(out1["a"], out2["a"])


def test_epsilon_monotone_in_delta_and_order_invariant() -> None:
    # Smaller delta demands a stricter tail bound -> larger epsilon.
    assert (
        epsilon_after(10, 4.0, 1e-6) > epsilon_after(10, 4.0, 1e-5) > epsilon_after(10, 4.0, 1e-3)
    )
    # RDP composition is commutative: order of noise multipliers does not change total epsilon.
    sched_a = [2.0, 4.0, 8.0, 4.0]
    sched_b = [8.0, 4.0, 2.0, 4.0]
    assert math.isclose(epsilon_for(sched_a, 1e-5), epsilon_for(sched_b, 1e-5), rel_tol=1e-12)
    # Negative or zero releases return 0.
    assert epsilon_after(-3, 2.0, 1e-5) == 0.0
    assert epsilon_for([], 1e-5) == 0.0


def test_multi_tensor_joint_clipping_preserves_direction() -> None:
    delta = {"a": torch.tensor([3.0, 0.0]), "b": torch.tensor([0.0, 4.0])}
    out, pre = privatize_update(
        delta, clip_norm=0.5, noise_multiplier=1e-12, generator=torch.Generator().manual_seed(0)
    )
    assert math.isclose(pre, 5.0, rel_tol=1e-6)
    assert torch.allclose(out["a"], torch.tensor([0.3, 0.0]), atol=1e-5)
    assert torch.allclose(out["b"], torch.tensor([0.0, 0.4]), atol=1e-5)
