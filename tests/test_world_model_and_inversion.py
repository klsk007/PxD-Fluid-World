"""Conservation, learning and sensor derivatives of the conditioned world model."""

import pytest
import torch

from pxd_fluid_world.geometry import (
    condition_vector,
    mac_to_collocated,
    make_cavity_domain,
    make_cylinder_domain,
    make_dam_domain,
    make_tube_domain,
)
from pxd_fluid_world.oracle_ns2d import NS2DOracle
from pxd_fluid_world.world_model import (
    MaskedLatentAutoencoder,
    PxDFluidWorldModel,
    UnconstrainedFluidBaseline,
)


def test_masked_autoencoder_odd_grid_and_face_reconstruction():
    torch.manual_seed(50)
    grid = make_dam_domain(11, 9)
    model = MaskedLatentAutoencoder(latent_channels=8)
    field = torch.randn(2, 2, 11, 9)
    speed = torch.tensor([0.4, 0.8])
    z = model.encode(field, grid, speed)
    assert z.shape == (2, 8, 5, 4)
    masked = field.masked_fill(~grid.fluid_mask, 0)
    torch.testing.assert_close(z, model.encode(masked, grid, speed))
    assert model.decode(z, grid)[..., ~grid.fluid_mask].count_nonzero() == 0
    faces = model(field, grid, speed)
    for face, solid in zip(faces, grid.solid):
        assert face[..., solid].count_nonzero() == 0
    assert torch.equal(faces[0][..., 0, -1], speed)


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-11), (torch.float32, 1e-5)])
@pytest.mark.parametrize("domain", [make_cavity_domain, make_cylinder_domain])
def test_conditioned_rollout_conserves_mass(domain, dtype, atol):
    torch.manual_seed(51)
    grid = domain(12, 8)
    model = PxDFluidWorldModel(8).to(dtype)
    baseline = UnconstrainedFluidBaseline(8).to(dtype)
    baseline.load_state_dict(model.state_dict(), strict=True)
    # A common unbatched state and a Cartesian product of boundary/property cases.
    speed = torch.tensor([[0.4], [0.9]], dtype=dtype)
    mu = torch.tensor([0.01, 0.04], dtype=dtype)
    cond = condition_vector(speed, 1.0, mu, grid)
    initial = grid.zeros(dtype=dtype)
    with torch.no_grad():
        projected, p = model.rollout(initial, cond, grid, 3, 0.02, return_pressure=True)
        raw = baseline.rollout(initial, cond, grid, 3, 0.02)
    assert p.shape == (2, 2, 3, 12, 8)
    assert p.isfinite().all()
    for face, solid, prescribed, bc in zip(
        projected, grid.solid, grid.dirichlet, grid.boundary_flux(cond[..., 0])
    ):
        assert face[..., solid].count_nonzero() == 0
        assert torch.equal(face[..., prescribed], bc.unsqueeze(-3).expand_as(face)[..., prescribed])
    assert grid.divergence(projected).abs().max() < atol
    assert (grid.divergence(raw).abs().amax((-2, -1)) > atol).all()
    assert not torch.equal(projected[0][0, 0], projected[0][0, 1])


def test_sparse_sensor_gradients_through_multiple_projected_steps():
    torch.manual_seed(52)
    grid = make_cavity_domain(8, 8)
    initial = grid.zeros(dtype=torch.float64)
    model = PxDFluidWorldModel(8).double()

    def loss(parameters):
        speed, mu = parameters.unbind()
        cond = condition_vector(speed, 1.0, mu, grid)
        faces = model.rollout(initial, cond, grid, 3, 0.02)
        probes = mac_to_collocated(faces)[..., [2, 4], [5, 6]]
        return (probes - 0.1).square().mean()

    params = torch.tensor([0.7, 0.03], dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(loss(params), params)
    assert (grad.abs() > 1e-9).all()
    with torch.no_grad():
        eps = 1e-6
        fd = torch.stack(
            [
                (loss(params + delta) - loss(params - delta)) / (2 * eps)
                for delta in eps * torch.eye(2, dtype=params.dtype)
            ]
        )
    torch.testing.assert_close(grad, fd, rtol=1e-5, atol=1e-10)


def test_projected_training_reduces_oracle_error():
    torch.manual_seed(53)
    grid = make_cavity_domain(8, 8)
    initial = grid.zeros(2)
    cond = condition_vector(torch.tensor([0.6, 0.8]), 1.0, torch.tensor([0.01, 0.03]), grid)
    target = mac_to_collocated(NS2DOracle().step(initial, cond, grid, 0.01))
    model = PxDFluidWorldModel(8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    losses = []
    for _ in range(5):
        optimizer.zero_grad()
        pred = mac_to_collocated(model(initial, cond, grid, 0.01))
        loss = (pred - target).square().mean()
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("builder", [make_tube_domain, make_cavity_domain])
def test_differentiable_boundary_profile(builder):
    torch.manual_seed(31)
    base = builder(8, 6)
    n = base.nx if base.name == "cavity" else base.ny
    profile = torch.linspace(0.5, 1, n, dtype=torch.double, requires_grad=True)
    grid = base.with_profile(profile)
    cond = condition_vector(profile.new_tensor(0.8), 1.1, 0.02, grid)
    for stepper in (NS2DOracle(), PxDFluidWorldModel(4).double()):
        velocity = stepper.step(grid.zeros(dtype=torch.double), cond, grid, 0.01)
        assert grid.divergence(velocity).abs().max() < 1e-11
        if base.name == "tube":
            assert torch.equal(velocity[0][0], 0.8 * profile)
        else:
            assert velocity[1][:, -1].count_nonzero() == 0
        probe = velocity[0][3, -1]
        (gradient,) = torch.autograd.grad(probe, profile)
        assert gradient.isfinite().all() and gradient.abs().sum() > 0
