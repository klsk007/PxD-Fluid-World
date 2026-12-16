"""Noisy inverse benchmark and end-to-end pressure probe checks."""

import pytest
import torch

from pxd_fluid_world.geometry import condition_vector, make_cavity_domain, make_tube_domain
from pxd_fluid_world.inverse_sensors import (
    SparseSensorSpec,
    invert_operating_conditions,
    run_inversion_demo,
)
from pxd_fluid_world.oracle_ns2d import NS2DOracle
from pxd_fluid_world.world_model import PxDFluidWorldModel


def test_recover_speed_and_viscosity_from_noisy_velocity():
    result = run_inversion_demo()
    assert result["noise_std"] > 0 and result["steps"] > 1
    assert result["u_bc_rel_error"] < 0.05
    assert result["mu_rel_error"] < 0.05


def test_pressure_and_velocity_probes_across_rk2_steps():
    grid = make_cavity_domain(6, 5)
    sensors = SparseSensorSpec(((1, 3), (4, 2)), include_pressure=True)
    oracle = NS2DOracle()
    u0 = grid.zeros(dtype=torch.float64)

    def loss(params):
        cond = condition_vector(*params, grid)
        states, p = oracle.rollout(u0, cond, grid, 2, 0.02, return_pressure=True)
        probes = sensors.sample(states, p)
        assert probes.shape == (2, 2, 3)
        torch.testing.assert_close(probes[:, 1, 2], p[:, 4, 2])
        assert states[0][1, 3, -1] > 0  # top lid drives tangential motion
        return probes.square().mean()

    params = torch.tensor([0.8, 1.2, 0.05], dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(loss(params), params)
    assert (grad.abs() > 1e-9).all()
    with torch.no_grad():
        h = 1e-5
        fd = torch.stack(
            [
                (loss(params + delta) - loss(params - delta)) / (2 * h)
                for delta in h * torch.eye(3, dtype=params.dtype)
            ]
        )
    torch.testing.assert_close(grad, fd, rtol=1e-5, atol=1e-10)


def test_fit_model_pressure_without_accumulating_model_gradients():
    torch.manual_seed(55)
    grid = make_tube_domain(6, 4)
    model = PxDFluidWorldModel(latent_channels=4).double()
    u0 = grid.zeros(dtype=torch.float64)
    sensors = SparseSensorSpec(((2, 1), (4, 2)), include_pressure=True)
    cond = condition_vector(torch.tensor(0.75, dtype=torch.float64), 1.0, 0.04, grid)
    states, p = model.rollout(u0, cond, grid, 2, 0.02, return_pressure=True)
    with pytest.raises(ValueError, match="pressure"):
        sensors.sample(states)
    observations = sensors.sample(states, p)
    result = invert_operating_conditions(
        model,
        u0,
        grid,
        sensors,
        observations,
        dt=0.02,
        initial_u_bc=0.5,
        initial_mu=0.03,
        max_iter=3,
    )
    assert abs(result.u_bc - 0.75) < 0.05
    assert all(param.grad is None for param in model.parameters())
