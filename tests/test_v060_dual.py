"""Paired trial histories must never alter the Sternheimer derivative."""

from pathlib import Path
from runpy import run_path

import pytest
import torch

from pxd_fluid_world import (
    MaskedEllipticSCF,
    V5AssimilationConfig,
    condition_vector,
    differentiable_obstacle_alpha,
    make_tube_domain,
    rollout_v5,
)
from pxd_fluid_world.insitu_predictor import DualInSituAdjointAccelerator


def _gradient(solver, trial):
    grid = solver.grid
    params = torch.tensor(
        [0.31 + 0.001 * trial, 0.47, 0.12, 1 + 0.01 * trial, 0.002],
        dtype=torch.double,
        requires_grad=True,
    )
    x, y, radius, speed, mu = params.unbind()
    alpha = differentiable_obstacle_alpha(grid, x, y, radius, alpha_min=0.01)
    cond = condition_vector(speed, 1, mu, grid)
    cfg = V5AssimilationConfig(dt=0.005, checkpoint_steps=0, advection_scheme="upwind")
    u, v = rollout_v5(grid, alpha, cond, 2, cfg, solver=solver)
    loss = (u[:, 5:8, 2:7] - 1.05).square().sum() + v[:, 4:8, 3:6].square().sum()
    return torch.autograd.grad(loss, params)[0]


@pytest.mark.parametrize("strategy", ["prev", "xl", "dual"])
def test_paired_trial_starts_match_unmodified_cold_sternheimer(strategy):
    grid = make_tube_domain(12, 12, lx=1)
    solver = DualInSituAdjointAccelerator(grid, strategy=strategy, capacity=2)
    cold = MaskedEllipticSCF(grid, preconditioner="multigrid", face_average="harmonic")
    for step in range(5):
        expected = _gradient(cold, step)
        with solver.trial() as stats:
            actual = _gradient(solver, step)
        assert stats.forward_solves == stats.adjoint_solves == 5
        assert (actual - expected).norm() / expected.norm() < 1e-8
        if strategy == "dual" and step >= 2:
            assert stats.forward_attempts == stats.adjoint_attempts == 5
            assert stats.forward_accepted > 0 and stats.adjoint_accepted > 0
    if strategy == "dual":
        assert len(solver._history) == 10
        for history in solver._history.values():
            assert len(history.network.samples) == 2
            assert not history.network.weights.requires_grad
            assert not history.previous.requires_grad


def test_nonfinite_and_high_residual_dual_guesses_fall_back_on_both_sides():
    grid = make_tube_domain(12, 12, lx=1)
    solver = DualInSituAdjointAccelerator(grid)
    prev = DualInSituAdjointAccelerator(grid, strategy="prev")
    for step in range(4):
        with prev.trial() as expected_stats:
            expected = _gradient(prev, step)
        if step >= 2:
            for history in solver._history.values():
                history.network.weights.fill_(float("nan") if step == 2 else 1e12)
        with solver.trial() as stats:
            actual = _gradient(solver, step)
        if step >= 2:
            assert stats.forward_attempts == stats.adjoint_attempts == 5
            assert stats.forward_accepted == stats.adjoint_accepted == 0
        assert stats.forward_iters == expected_stats.forward_iters
        assert stats.adjoint_iters == expected_stats.adjoint_iters
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_incomplete_trial_cannot_leave_partial_history():
    grid = make_tube_domain(8, 8, lx=1)
    solver = DualInSituAdjointAccelerator(grid)
    with pytest.raises(RuntimeError, match="one adjoint"):
        with solver.trial():
            solver.project(grid.zeros(dtype=torch.double))
    with solver.trial() as stats:
        _gradient(solver, 0)
    assert stats.forward_attempts == stats.adjoint_attempts == 0
    solver.reset_history()
    assert not solver._history


def test_common_path_4dvar_cost_and_gradient_reporting():
    module = run_path(str(Path(__file__).parents[1] / "benchmarks" / "v060_dual.py"))
    report = module["run_dual"]("cpu", sizes=(12,), trials=4, horizon=2)
    methods = report["cases"][0]["methods"]
    assert set(methods) == {"cold", "prev", "xl", "dual"}
    cold = methods["cold"]
    reference = torch.tensor(cold["gradients"], dtype=torch.double)
    for row in methods.values():
        gradients = torch.tensor(row["gradients"], dtype=torch.double)
        errors = (gradients - reference).norm(dim=-1) / reference.norm(dim=-1)
        assert errors.max() < 1e-8
        assert row["max_gradient_rel_error"] == pytest.approx(errors.max().item(), abs=1e-18)
        assert row["loss"][-1] < row["loss"][0]
        assert row["wall_ms"] == sum(row["total_ms"])
        overhead = sum(sum(row[key]) for key in ("infer_ms", "train_ms", "safeguard_ms"))
        assert row["wall_ms"] > row["solver_ms"] + overhead
        assert row["effective_speedup"] == cold["wall_ms"] / row["wall_ms"]
        assert row["classical_speedup"] == cold["solver_ms"] / row["solver_ms"]
    assert all(sum(methods["dual"][key]) > 0 for key in ("train_ms", "infer_ms", "safeguard_ms"))
