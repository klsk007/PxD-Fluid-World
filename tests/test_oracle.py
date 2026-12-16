"""Physical checks for explicit pressure-projected midpoint integration."""

import pytest
import torch

from pxd_fluid_world.geometry import (
    condition_vector,
    make_cavity_domain,
    make_cylinder_domain,
    make_dam_domain,
    make_tube_domain,
)
from pxd_fluid_world.oracle_ns2d import NS2DConfig, NS2DOracle


@pytest.mark.parametrize("domain", [make_cavity_domain, make_cylinder_domain, make_dam_domain])
def test_conditioned_rollouts_stable_and_solenoidal(domain):
    grid = domain(12, 8)
    solver = NS2DOracle(NS2DConfig(dt=0.01))
    speeds = torch.tensor([[0.5], [1.0]], dtype=torch.float64)
    viscosities = torch.tensor([0.01, 0.04], dtype=torch.float64)
    cond = condition_vector(speeds, 1.0, viscosities, grid)
    initial = solver.initial_state(cond, grid)
    states, pressure = solver.rollout(initial, cond, grid, 5, return_pressure=True)
    assert pressure.shape == (2, 2, 5, 12, 8) and pressure.isfinite().all()
    assert pressure[..., ~grid.fluid_mask].count_nonzero() == 0
    for faces, walls, fixed, bc in zip(
        states, grid.solid, grid.dirichlet, grid.boundary_flux(cond[..., 0])
    ):
        assert faces[..., walls].count_nonzero() == 0
        assert torch.equal(faces[..., fixed], bc.unsqueeze(-3).expand_as(faces)[..., fixed])

    stats = solver.diagnostics(states, grid)
    assert stats["divergence_linf"].shape == (2, 2, 5)
    assert stats["divergence_linf"].max() < 1e-11
    energy = stats["kinetic_energy"]
    assert (energy > 0).all() and (energy < 4 * grid.lx * grid.ly * speeds[..., None] ** 2).all()
    assert stats["enstrophy"].isfinite().all() and (stats["enstrophy"] > 0).all()
    assert not torch.allclose(states[0][:, 0], states[0][:, 1])
    if grid.name == "cavity":
        assert initial[0].count_nonzero() == 0
        assert (states[0][..., grid.nx // 2, -1] > 0).all()
        assert (states[0][..., grid.nx // 2, 1] < 0).all()
        assert pressure.mean((-2, -1)).abs().max() < 1e-12


def test_plug_flow_and_density_scaling_at_fixed_kinematic_viscosity():
    grid = make_tube_domain(8, 6)
    solver = NS2DOracle()
    rho = torch.tensor([1.0, 2.0], dtype=torch.float64)
    cond = condition_vector(0.75, rho, 0.03 * rho, grid)
    initial = solver.initial_state(cond, grid)
    torch.testing.assert_close(initial[0], torch.full_like(initial[0], 0.75))
    assert initial[1].abs().max() < 1e-12
    diagnostics = solver.diagnostics(initial, grid)
    expected = torch.full_like(rho, 0.5 * grid.lx * grid.ly * 0.75**2)
    torch.testing.assert_close(diagnostics["kinetic_energy"], expected)
    assert diagnostics["enstrophy"].max() < 1e-22
    state, p = solver.step(initial, cond, grid, return_pressure=True)
    for faces in state:
        torch.testing.assert_close(faces[0], faces[1])
    assert p[0].abs().max() > 1e-3
    torch.testing.assert_close(p[1], 2 * p[0])
