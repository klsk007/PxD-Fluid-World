"""4D-Var tests on synthetic fields, independent of cluster timing."""

from dataclasses import replace

import pytest
import torch

from pxd_fluid_world import (
    MaskedEllipticSCF,
    PhysicalProbeSpec,
    PxDFluidWorldModelV5,
    V5AssimilationConfig,
    condition_vector,
    invert_long_horizon_vortex_4dvar,
    make_tube_domain,
    rollout_v5,
)

SITES = PhysicalProbeSpec(((0.25, 0.31), (0.57, 0.48), (0.69, 0.35), (0.9, 0.92)))


@pytest.mark.parametrize("learned", [False, True])
def test_v5_checkpoint_reuses_trial_without_truncating_gradient(learned):
    grid = make_tube_domain(8, 8, lx=1)
    torch.manual_seed(517)
    model = PxDFluidWorldModelV5(4, 1).double() if learned else None
    cfg = V5AssimilationConfig(horizon_schedule=(3,), dt=0.01)
    alpha = (0.5 + 0.5 * torch.rand(8, 8, dtype=torch.double)).requires_grad_()
    speed = alpha.new_tensor(1.0, requires_grad=True)
    solver = MaskedEllipticSCF(grid, preconditioner="multigrid", face_average="harmonic")

    def run(chunk):
        cond = condition_vector(speed, 1.0, 0.001, grid)
        solver.reset_timings()
        fields = rollout_v5(
            grid, alpha, cond, 3, replace(cfg, checkpoint_steps=chunk), model, solver
        )
        value = SITES.sample(fields, grid)[-1].square().mean()
        grad = torch.autograd.grad(value, (alpha, speed))
        assert solver.mg_setup_count == 2
        return value.detach(), *grad

    ref = run(0)
    torch.testing.assert_close(run(2), ref, rtol=1e-11, atol=1e-12)
    assert ref[1].norm() > 0 and ref[2].abs() > 0


def test_gauss_newton_recovers_speed_and_viscosity_with_fixed_shape_limit():
    grid = make_tube_domain(8, 8, lx=1)
    cfg = V5AssimilationConfig(
        dt=0.025,
        horizon_schedule=(4,),
        iterations=6,
        condition_interval=1,
        initial_u_in=0.98,
        initial_mu=0.0016,
        checkpoint_steps=0,
        lr=1e-12,
    )
    alpha = torch.full((8, 8), cfg.initial_logit, dtype=torch.double).sigmoid()
    alpha = cfg.alpha_min + (1 - cfg.alpha_min) * alpha
    cond = condition_vector(alpha.new_tensor(1.05), 1.0, 0.0012, grid)
    data = SITES.sample(rollout_v5(grid, alpha, cond, 4, cfg), grid)
    initial = invert_long_horizon_vortex_4dvar(
        grid, SITES, data, config=replace(cfg, fixed_init=True)
    )
    result = invert_long_horizon_vortex_4dvar(grid, SITES, data, config=cfg)
    assert result.loss_history[:1] == initial.loss_history
    assert initial.mu == pytest.approx(0.0016)
    assert result.loss_history[-1] < 1e-3 * initial.loss_history[0]
    assert result.u_in == pytest.approx(1.05, rel=1e-3)
    assert abs(result.mu - 0.0012) < abs(initial.mu - 0.0012)
    assert result.peak_divergence < 1e-11


def test_projection_control_is_independent_of_time_step_and_viscosity():
    grid = make_tube_domain(8, 8, lx=1)
    cfg = V5AssimilationConfig(
        horizon_schedule=(1,), projection_only=True, optimize_conditions=False
    )
    a = torch.linspace(0.2, 1, 64, dtype=torch.double).reshape(8, 8)
    frames = [
        rollout_v5(grid, a, condition_vector(1.0, 1.0, mu, grid), 1, replace(cfg, dt=dt))
        for dt, mu in ((0.01, 0.002), (0.04, 0.001))
    ]
    torch.testing.assert_close(*frames, rtol=0, atol=0)
    assert frames[0][0].shape == (1, 9, 8)
    with pytest.raises(ValueError, match="fixed conditions"):
        replace(cfg, optimize_conditions=True)
    with pytest.raises(ValueError, match="geometry scales"):
        replace(cfg, geometry_scales=(1, 4))
