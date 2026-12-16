"""Finite-volume identities, accuracy, gauges and one-solve implicit gradients."""

from unittest.mock import patch

import pytest
import torch

from pxd_fluid_world.elliptic_scf import MaskedEllipticSCF
from pxd_fluid_world.geometry import (
    MaskedMACGrid,
    collocated_to_mac,
    mac_to_collocated,
    make_cavity_domain,
    make_cylinder_domain,
    make_dam_domain,
    make_tube_domain,
)

BUILDERS = (make_cavity_domain, make_tube_domain, make_cylinder_domain, make_dam_domain)


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("variable", [False, True])
def test_batched_projection(builder, variable):
    torch.manual_seed(40)
    grid = builder(14, 10)
    x, y = grid.zeros(2, 3, dtype=torch.double)
    x.normal_()
    y.normal_()
    # One exactly quiescent batch member exercises early convergence.
    x[0, 0].zero_()
    y[0, 0].zero_()
    speed = torch.tensor([[0.0, 0.6, 1.1], [0.4, 1.0, 1.2]], dtype=x.dtype)
    flux = grid.boundary_flux(speed)
    alpha = torch.rand_like(x[..., 1:, :]) + 0.3 if variable else None
    solver = MaskedEllipticSCF(grid)
    projected, p = solver.project((x, y), flux, alpha)
    assert grid.divergence(projected).abs().max() < 1e-11
    assert p.shape == (2, 3, 14, 10)
    assert p[..., ~grid.fluid_mask].count_nonzero() == 0
    assert p[0, 0].count_nonzero() == 0
    for region in grid.closed_regions:
        assert p[..., region].mean(-1).abs().max() < 1e-14
    for face, bc, solid, driven in zip(projected, flux, grid.solid, grid.dirichlet):
        assert face[..., solid].count_nonzero() == 0
        assert torch.equal(face[..., driven], bc[..., driven])
    again, dp = solver.project(projected, flux, alpha)
    torch.testing.assert_close(again, projected, rtol=0, atol=1e-12)
    assert dp.abs().max() < 1e-12


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("nx,ny", [(32, 32), (16, 12)])
def test_float32_fine_grid_refinement(builder, nx, ny):
    torch.manual_seed(123)
    grid = builder(nx, ny)
    tentative = tuple(t.normal_() for t in grid.zeros())
    alpha = torch.rand(nx, ny) + 0.5
    solver = MaskedEllipticSCF(grid)
    velocity, p = solver.project(tentative, alpha=alpha)
    reference, _ = solver.project(tuple(f.double() for f in tentative), alpha=alpha.double())
    assert p.dtype == torch.float32
    assert grid.divergence(velocity).abs().max() < 1e-6
    for f, ref in zip(velocity, reference):
        assert f.dtype == torch.float32
        torch.testing.assert_close(f.double(), ref, atol=2e-6, rtol=0)


@pytest.mark.parametrize("builder", [make_cavity_domain, make_cylinder_domain])
def test_implicit_adjoint_against_central_differences(builder):
    torch.manual_seed(21)
    grid = builder(8, 6)
    solver = MaskedEllipticSCF(grid)
    x, y = (t.normal_() for t in grid.zeros(dtype=torch.double))
    bx, by = grid.zeros(dtype=torch.double)
    if grid.name == "cavity":
        # Tangent directions stay in the compatible, zero-total-flux subspace.
        by[1, -1], by[-2, -1] = 0.13, -0.13
    else:
        bx[0] = torch.linspace(0.2, 1, grid.ny)
    alpha = 0.5 + torch.rand(grid.nx, grid.ny, dtype=x.dtype)
    inputs = [t.requires_grad_() for t in (x, y, bx, by, alpha)]
    wx, wy, wp = (torch.randn_like(t) for t in (x, y, alpha))

    def loss(x, y, bx, by, a):
        (u, v), p = solver.project((x, y), (bx, by), a)
        return (wx * u.sin()).sum() + (wy * v.tanh()).sum() + (wp * p.square()).sum()

    value = loss(*inputs)
    with patch.object(solver, "_pcg", wraps=solver._pcg) as adjoint:
        gradients = torch.autograd.grad(value, inputs)
        assert adjoint.call_count == 1
    assert gradients[4][~grid.fluid_mask].count_nonzero() == 0
    with torch.no_grad():
        for i in (0, 1, 3 if grid.name == "cavity" else 2, 4):
            direction = torch.randn_like(inputs[i])
            if i == 3:
                direction[:, -1] -= direction[:, -1].mean()
            h = 2e-6
            plus, minus = inputs.copy(), inputs.copy()
            plus[i] = inputs[i] + h * direction
            minus[i] = inputs[i] - h * direction
            fd = (loss(*plus) - loss(*minus)) / (2 * h)
            actual = (gradients[i] * direction).sum()
            assert fd.abs() > 1e-7
            assert ((actual - fd) / fd).abs() < 1e-5


def test_weighted_integration_by_parts_and_outlet_location():
    grid = make_cylinder_domain(13, 9)
    p = torch.randn(13, 9, dtype=torch.double)
    velocity = tuple(t.normal_() * m for t, m in zip(grid.zeros(dtype=p.dtype), grid.active))
    g = grid.gradient(p)
    # Face volumes equal cell volume except for the half-duals at the outlet.
    pairing = sum(
        (v * a * (1 - 0.5 * o.double())).sum() for v, a, o in zip(velocity, g, grid.outlet)
    )
    torch.testing.assert_close(pairing, -(grid.divergence(velocity) * p).sum())
    torch.testing.assert_close(g[0][-1], -2 * p[-1] / grid.dx)


def test_disjoint_neumann_pockets_and_anchored_component():
    fluid = torch.ones(10, 5, dtype=torch.bool)
    fluid[2] = fluid[6] = False
    grid = MaskedMACGrid(10, 5, fluid_mask=fluid, name="tube", u_bc=0)
    assert len(grid.closed_regions) == 2
    data = tuple(t.normal_() for t in grid.zeros(dtype=torch.double))
    projected, p = MaskedEllipticSCF(grid)(data)
    assert grid.divergence(projected).abs().max() < 1e-11
    for region in grid.closed_regions:
        assert p[region].mean().abs() < 1e-14
    with pytest.raises(ValueError, match="Unbalanced"):
        MaskedEllipticSCF(grid)(data, grid.boundary_flux(1.0))


def test_invalid_coefficients_and_unconverged_solve():
    grid = make_tube_domain(8, 6)
    with pytest.raises(ValueError, match="alpha"):
        MaskedEllipticSCF(grid).project(grid.zeros(), alpha=0.0)
    with pytest.raises(RuntimeError, match="converge"):
        MaskedEllipticSCF(grid, max_iter=1).project(grid.zeros())


def test_interpolation_axes_and_constant_fields():
    fields = torch.randn(2, 3, 2, 1, 1).expand(2, 3, 2, 8, 6)
    x, y = collocated_to_mac(fields)
    assert x.shape == (2, 3, 9, 6) and y.shape == (2, 3, 8, 7)
    torch.testing.assert_close(mac_to_collocated((x, y)), fields)
