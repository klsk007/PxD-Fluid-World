"""Small, deterministic CPU checks for irregular 3-D MAC dynamics."""

from dataclasses import FrozenInstanceError
from unittest.mock import patch

import pytest
import torch
from torch.nn.functional import avg_pool3d

from pxd_fluid_world.turb3d.elliptic_scf_3d import MaskedEllipticSCF3D
from pxd_fluid_world.turb3d.geom3d import (
    OOD_GEOMETRIES,
    Obstacle3DDNS,
    cell_velocity,
    geometry_features,
    sdf3d,
)
from pxd_fluid_world.turb3d.geom_latent_world_3d import (
    PxD3DGeomLatentWorldModel,
    Unconstrained3DGeomBaseline,
    _sgs_rate,
    invert_freeform_3d_obstacle,
)

FP = torch.float64
CUBE = (16, 16, 16)
DUCT = (16, 12, 12)


def _trial(solver, rng):
    x, y, z = [torch.randn(m.shape, generator=rng, dtype=FP) for m in solver.faces]
    x[-1] = x[0]
    return x, y, z


def _assert_fluxes(solver, velocity):
    assert solver.divergence(*velocity).abs().max() < 1e-11
    for face, mask in zip(velocity, solver.faces):
        assert face[~mask].count_nonzero() == 0


@pytest.mark.parametrize("name", OOD_GEOMETRIES)
@pytest.mark.parametrize("variable", [False, True])
def test_prepared_masked_projection(name, variable):
    phi = sdf3d(name, CUBE)
    solver = MaskedEllipticSCF3D(phi > 0, 1 / 16)
    velocity = _trial(solver, torch.Generator().manual_seed(90))
    alpha = torch.ones_like(phi)
    if variable:
        alpha[phi < 0.12] = 0.01
    plan = solver.prepare(alpha)
    assert plan.level_shapes == (CUBE, (8, 8, 8))
    result = solver.project(*velocity, plan=plan)
    _assert_fluxes(solver, result[:3])
    assert torch.equal(result[0][[0, -1]], velocity[0][[0, -1]])
    assert result[3][~solver.fluid].count_nonzero() == 0
    assert result[3][solver.fluid].mean().abs() < 1e-12
    warm = solver.project(*velocity, plan=plan, p_init=result[3])
    _assert_fluxes(solver, warm[:3])
    assert solver.setup_count == 1
    cold = solver.project(*velocity, alpha=alpha)
    torch.testing.assert_close(cold, result, rtol=0, atol=0)


def test_plan_trial_ownership_and_version():
    mask = sdf3d("elbow", DUCT) > 0
    solver = MaskedEllipticSCF3D(mask, 1 / 12)
    velocity = _trial(solver, torch.Generator().manual_seed(29))
    alpha = torch.ones_like(mask, dtype=FP)
    plan = solver.prepare(alpha)
    with pytest.raises(FrozenInstanceError):
        plan._alpha = None
    with pytest.raises(ValueError, match="another solver"):
        MaskedEllipticSCF3D(mask, 1 / 12).project(*velocity, plan=plan)
    with pytest.raises(ValueError, match="different alpha"):
        solver.project(*velocity, alpha=alpha.clone(), plan=plan)
    alpha.mul_(0.5)
    with pytest.raises(ValueError, match="changed in place"):
        solver.project(*velocity, plan=plan)
    with pytest.raises(ValueError, match="positive"):
        solver.prepare(0)


def test_neumann_components_need_individually_balanced_fluxes():
    fluid = torch.ones(DUCT, dtype=torch.bool)
    fluid[:, 5] = False
    solver = MaskedEllipticSCF3D(fluid, 1 / 12, preconditioner="jacobi", check_interval=8)
    u, v, w = _trial(solver, torch.Generator().manual_seed(3))
    u[0] = u[-1] = 1
    x, y, z, p = solver.project(u, v, w)
    _assert_fluxes(solver, (x, y, z))
    assert p[:, :5].mean().abs() < 1e-12
    assert p[:, 6:].mean().abs() < 1e-12
    # Globally balanced but physically incompatible in both ducts.
    u[0, 1, 1] += 1
    u[0, 8, 1] -= 1
    with pytest.raises(ValueError, match="Unbalanced"):
        solver.project(u, v, w)


def test_sternheimer_velocity_boundary_and_voxel_vjp():
    rng = torch.Generator().manual_seed(91)
    solver = MaskedEllipticSCF3D(sdf3d("torus", DUCT) > 0, 1 / 12)
    alpha = 0.25 + 0.75 * torch.rand(DUCT, generator=rng, dtype=FP)
    params = [x.requires_grad_() for x in (*_trial(solver, rng), alpha)]
    weights = [torch.randn(x.shape, generator=rng, dtype=FP) for x in params]

    def loss(args):
        out = solver.project(*args[:3], plan=solver.prepare(args[3]))
        if torch.is_grad_enabled():
            # Only fixed-point pressure and alpha persist on the autograd node.
            assert len(out[0].grad_fn.saved_tensors) == 2
        return sum((x * h).sum() for x, h in zip(out, weights))

    grad = torch.autograd.grad(loss(params), params)
    assert solver.last_adjoint_iterations > 0
    eps = 1e-5
    with torch.no_grad():
        for mode, i in (("u", 0), ("v", 1), ("w", 2), ("boundary", 0), ("alpha", 3), ("voxel", 3)):
            d = torch.randn(params[i].shape, generator=rng, dtype=FP)
            if mode == "u":
                d[0] = d[-1] = 0
            elif mode == "boundary":
                d[1:-1] = 0
                d[-1] = d[0]
            elif mode == "voxel":
                d.zero_()
                d[8, 5, 5] = 1
            plus, minus = params.copy(), params.copy()
            plus[i], minus[i] = params[i] + eps * d, params[i] - eps * d
            fd = (loss(plus) - loss(minus)) / (2 * eps)
            adjoint = (grad[i] * d).sum()
            assert abs(fd) > 1e-8
            assert abs((fd - adjoint) / fd) < 1e-5, mode


def test_sdf_training_partition_and_surface_features():
    held_out = [sdf3d(name, CUBE) for name in OOD_GEOMETRIES]
    training = [sdf3d("train", CUBE, seed=i) for i in range(8)]
    assert len({(p < 0).numpy().tobytes() for p in held_out + training}) == 12
    assert (sdf3d("torus", CUBE)[:, 8, 8] > 0).all()
    for phi in held_out + training:
        assert phi.min() < 0 < phi.max()
        chi, n, alpha = geometry_features(phi, 1 / 16)
        assert chi.min() == 0 and chi.max() <= 1
        assert alpha.min() >= 0.01 and alpha.max() == 1
        interface = (chi > 0) & (chi < 1)
        assert interface.any()
        lengths = n.norm(dim=0)[interface]
        torch.testing.assert_close(lengths, torch.ones_like(lengths))
        assert torch.equal(phi <= 0, chi >= 0.5)


def test_obstacle_dns_mac_step_and_reuse():
    dns = Obstacle3DDNS(sdf3d("sphere", DUCT))
    start = dns.initial()
    _assert_fluxes(dns.solver, start)
    state = dns.step(dns.step(start, 0.002), 0.001)
    _assert_fluxes(dns.solver, state)
    assert dns.solver.setup_count == 1
    assert dns.drag_coefficient().isfinite()
    assert (cell_velocity(*state) - cell_velocity(*start)).abs().max() > 1e-6
    assert cell_velocity(*state)[:, ~dns.fluid].count_nonzero() == 0


def test_matched_rollout_uses_the_latent_grid_until_terminal_decode():
    phi = sdf3d("elbow", CUBE)
    state = Obstacle3DDNS(phi).initial()
    model = PxD3DGeomLatentWorldModel()
    baseline = Unconstrained3DGeomBaseline()
    baseline.load_state_dict(model.state_dict(), strict=True)
    context = model.prepare(phi)
    for net in (model, baseline):
        z = net.encode(state, context)
        assert z.shape == (1, model.channels, 4, 4, 4)
        with (
            patch.object(net, "decode", side_effect=AssertionError("intermediate decode")),
            patch.object(net, "encode", side_effect=AssertionError("re-encode")),
            patch.object(context.fine_solver, "project", side_effect=AssertionError("fine solve")),
            patch.object(context.solver, "project", wraps=context.solver.project) as project,
        ):
            terminal = net.rollout_latent(z, 0.008, 4, context)
            assert project.call_count == (4 if net is model else 0)
            assert all(call.kwargs["plan"] is context.plan for call in project.call_args_list)
        assert not torch.equal(z, terminal)
        if net is model:
            _assert_fluxes(context.solver, net.latent_velocity(terminal, context))
        prediction = net.decode(terminal, context)
        assert all(x.isfinite().all() for x in prediction)
        if net is model:
            _assert_fluxes(context.fine_solver, prediction)
        sum(x.square().mean() for x in prediction).backward()
        for layer in (net.encoder, net.closure, net.decoder):
            g = layer[0].weight.grad
            assert g.isfinite().all() and g.abs().max() > 0
    assert context.solver.setup_count == context.fine_solver.setup_count == 1


def test_positive_sgs_viscosity_removes_energy():
    q = torch.randn(3, 8, 6, 6, dtype=FP)
    viscosity = torch.rand_like(q)
    rate = _sgs_rate(q, viscosity)
    assert (q * rate).sum() < 0
    assert rate.sum(dim=(1, 2, 3)).abs().max() < 1e-12
    assert _sgs_rate(q, -viscosity).equal(-rate)


def test_non_twin_freeform_smoke():
    rng = torch.Generator().manual_seed(925)
    dns = Obstacle3DDNS(sdf3d("sphere", (32, 32, 32)))
    truth = avg_pool3d(cell_velocity(*dns.step(dns.initial(), 0.002)), 2)
    mask = avg_pool3d((~dns.fluid).double()[None], 2)[0] >= 0.5
    loc = torch.randint(16, (128, 3), generator=rng)
    data = truth[(slice(None), *loc.T)].T + 0.001 * torch.randn(loc.shape, generator=rng, dtype=FP)
    result = invert_freeform_3d_obstacle(CUBE, loc, data, iterations=3, true_mask=mask)
    assert result.logits.shape == CUBE
    assert result.logits.std() > 0
    assert 0.01 <= result.alpha.min() < result.alpha.max() <= 1
    assert result.velocity.shape == truth.shape and result.velocity.isfinite().all()
    assert len(result.iou_history) == len(result.loss_history) == 4
    assert result.iou_history[0] == 0
    assert result.objective_history[-1] < result.objective_history[0]
    blind = invert_freeform_3d_obstacle(CUBE, loc, data, iterations=3)
    assert blind.logits.equal(result.logits)
