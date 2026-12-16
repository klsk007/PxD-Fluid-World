"""Matched V5 training on sharp states and directional fine-grid responses."""

from pathlib import Path
from time import perf_counter

import torch

from pxd_fluid_world import (
    MaskedEllipticSCF,
    MaskedMACGrid,
    NS2DConfig,
    NS2DOracle,
    condition_vector,
    mac_to_collocated,
    make_tube_domain,
)
from pxd_fluid_world.inverse_sensors import restrict_mac
from pxd_fluid_world.oracle_ns2d import BrinkmanIMEXRK2, solid_mask
from pxd_fluid_world.world_model import (
    PxDFluidWorldModelV5,
    UnconstrainedFluidBaselineV5,
    jacobian_matching_loss,
)

from comparison_v040 import random_geometries, sync
from inverse_v040 import SEED

EPS = 0.01
JM_WEIGHT = 0.003


def _conditions(grid, speed, mu):
    """Nominal, ±log mu, ±log U, ±geometry. Re varies with the conditions."""
    delta = torch.tensor([0, 1, -1, 0, 0, 0, 0], device=grid.device, dtype=torch.float64)
    return condition_vector(
        speed * torch.exp(EPS * delta.roll(2)), 1, mu * torch.exp(EPS * delta), grid
    )


def _sharp(grid, cond, steps, dt):
    config = NS2DConfig(dt=dt / 2, preconditioner="multigrid", advection_scheme="muscl")
    oracle = NS2DOracle(config)
    initial = oracle.initial_state(cond, grid)
    trajectory = oracle.rollout(initial, cond, grid, steps * 2)
    sampled = tuple(x[..., 1::2, :, :] for x in trajectory)
    return mac_to_collocated(restrict_mac(sampled, 2))


@torch.no_grad()
def sharp_tangent_pair(mask, speed, mu, device, steps, dt):
    """Fine-grid +h, -h viscosity responses on the coarse comparison grid."""
    fine = MaskedMACGrid(*mask.shape, name="tube", fluid_mask=~mask).to(device)
    cond = _conditions(fine, speed, mu)[1:3]
    return _sharp(fine, cond, steps, dt)


def viscosity_score(predicted, reference):
    """Cosine and relative norm across all frames, components and spatial cells."""
    if predicted.shape != reference.shape or reference.shape[0] != 2:
        raise ValueError("expected matching plus/minus viscosity trajectories")
    p, r = ((pair[0] - pair[1]).flatten() / (2 * EPS) for pair in (predicted, reference))
    if not r.norm() > 0:
        raise ValueError("undefined viscosity score with zero reference tangent")
    cosine = torch.nn.functional.cosine_similarity(p, r, dim=0)
    return cosine.item(), (p.norm() / r.norm()).item()


def _solver(grid):
    return MaskedEllipticSCF(
        grid, preconditioner="multigrid", face_average="harmonic", cuda_graphs=True
    )


def _geometry_pairs(alpha, rng):
    """Perturb the fractional interface with seeded Rademacher directions."""
    signs = torch.randint(2, alpha.shape, generator=rng).to(alpha) * 2 - 1
    delta = EPS * signs * ((alpha > 0.01 + EPS) & (alpha < 1 - EPS))
    if not delta.any():
        raise ValueError("need a fractional boundary for a two-sided alpha tangent")
    return torch.stack((alpha + delta, alpha - delta))


def _porous(grid, solver, cond, alpha, steps, dt):
    """Use 2x2 prolongation of the same geometry for both fine perturbations."""
    fine_alpha = alpha.repeat_interleave(2, -2).repeat_interleave(2, -1)
    integrator = BrinkmanIMEXRK2(grid, cond, fine_alpha, dt / 2, solver=solver)
    state = integrator.initial_state()
    frames = []
    for _ in range(steps):
        state = integrator.step(integrator.step(state))
        frames.append(mac_to_collocated(restrict_mac(state, 2)))
    return torch.stack(frames, -4)


@torch.no_grad()
def _training_data(grid, steps, dt, held_out, count):
    device, n = grid.device, grid.nx
    records, grids, conds, media, states = [], [], [], [], []
    sync(device)
    start = perf_counter()
    for family, mask, speed, mu, key in random_geometries(2 * n, count, held_out):
        fine = MaskedMACGrid(2 * n, 2 * n, name="tube", fluid_mask=~mask).to(device)
        cond = _conditions(fine, speed, mu)
        chi = mask.to(device).double().reshape(n, 2, n, 2).mean((1, 3))
        alpha = 1 - 0.99 * chi
        grids.append(fine)
        conds.append(cond)
        media.append(alpha)
        states.append(_sharp(fine, cond[0], steps, dt))
        records.append(
            dict(
                family=family,
                mask_sha256=key,
                u_in=speed,
                mu=mu,
                solid_cells=int(solid_mask(alpha).sum()),
            )
        )
        if len(states) % 4 == 0:
            print("V5 sharp states", len(states), flush=True)
    states = torch.stack(states)
    conds, media = torch.stack(conds), torch.stack(media)
    sync(device)
    state_seconds = perf_counter() - start

    # A hard binary raster has no useful infinitesimal alpha derivative.
    # Keep the sharp target for log mu and log U, but use a fine differentiable
    # Brinkman reference for the two geometry perturbations.
    start = perf_counter()
    rng = torch.Generator().manual_seed(SEED + 1)
    conditions = []
    for i, fine in enumerate(grids):
        conditions.append(_sharp(fine, conds[i, 1:5], steps, dt))
        if (i + 1) % 4 == 0:
            print("V5 sharp condition pairs", i + 1, flush=True)
    fine = make_tube_domain(2 * n, 2 * n, lx=1).to(device)
    solver = _solver(fine)
    pairs = torch.stack([_geometry_pairs(a, rng) for a in media])
    geometry = []
    for c, a in zip(conds[:, 5:].split(4), pairs.split(4)):
        geometry.append(_porous(fine, solver, c, a, steps, dt))
    media = torch.cat((media[:, None].expand(-1, 5, -1, -1), pairs), 1)
    targets = torch.cat((states[:, None], torch.stack(conditions), torch.cat(geometry)), 1)
    sync(device)
    info = dict(
        train_cases=records,
        state_seconds=state_seconds,
        tangent_seconds=perf_counter() - start,
        epsilon=EPS,
        geometry_seed=SEED + 1,
        seed=SEED,
        reference="sharp MUSCL for state, log mu, log U. Fine porous MUSCL for alpha pairs.",
    )
    return (conds, media, targets), info


def _train(name, model, grid, data, steps, dt, jm_weight, fast):
    conds, media, targets = data
    batch = 2 if fast else 4
    stages = [(1, 1), (steps, 1)] if fast else [(1, 64), (2, 40), (steps, 24)]
    updates = sum(count for _, count in stages)
    rng = torch.Generator().manual_seed(SEED)
    solver = _solver(grid)
    history = []
    model.train()
    sync(grid.device)
    start = perf_counter()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=0.00006)
    width = 7 if jm_weight else 1
    for horizon, count in stages:
        for _ in range(count):
            ids = torch.randint(len(media), (batch,), generator=rng).to(grid.device)
            cond, alpha = conds[ids, :width], media[ids, :width]
            target = targets[ids, :width, :horizon]
            optimizer.zero_grad(set_to_none=True)
            velocity = model.rollout(None, cond, grid, horizon, dt, alpha=alpha, solver=solver)
            prediction = mac_to_collocated(velocity)
            state_mse = (prediction[:, 0] - target[:, 0]).square().mean()
            tangent_loss = state_mse.new_zeros(())
            if jm_weight:
                tangent_loss = jacobian_matching_loss(
                    prediction[:, 1:].unflatten(1, (3, 2)),
                    target[:, 1:].unflatten(1, (3, 2)),
                    epsilon=EPS,
                )
            loss = state_mse + jm_weight * tangent_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            history.append(torch.stack((loss, state_mse, tangent_loss)).detach())
        print(name, "updates", len(history), "loss", history[-1].tolist(), flush=True)
    sync(grid.device)
    seconds = perf_counter() - start
    model.eval().requires_grad_(False)
    if not fast:
        Path("checkpoints").mkdir(exist_ok=True)
        torch.save(model.state_dict(), f"checkpoints/v050_{name.replace(' ', '_')}.pt")
    losses = torch.stack(history)
    return dict(
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=seconds,
        stages=stages,
        batch_size=batch,
        updates=updates,
        jm_weight=jm_weight,
        loss_history=losses[:, 0].tolist(),
        state_mse=losses[:, 1].tolist(),
        jm_history=losses[:, 2].tolist() if jm_weight else None,
    )


def train_models(grid, steps, dt, held_out, fast=False):
    """Use identical weights and geometry minibatches for all three networks."""
    data, info = _training_data(grid, steps, dt, held_out, 4 if fast else 36)
    torch.manual_seed(SEED)
    kwargs = dict(channels=6, modes=2) if fast else dict(channels=16, modes=3)
    models = {
        "PxD JM": PxDFluidWorldModelV5(**kwargs).to(grid.device),
        "PxD MSE": PxDFluidWorldModelV5(**kwargs).to(grid.device),
        "No SCF": UnconstrainedFluidBaselineV5(**kwargs).to(grid.device),
    }
    for name in ("PxD MSE", "No SCF"):
        models[name].load_state_dict(models["PxD JM"].state_dict())
    info.update(architecture=kwargs, training={})
    for name, model in models.items():
        weight = 0 if name == "PxD MSE" else JM_WEIGHT
        result = _train(name, model, grid, data, steps, dt, weight, fast)
        cost = info["state_seconds"] + (info["tangent_seconds"] if weight else 0)
        result.update(training_data_seconds=cost, offline_seconds=cost + result["seconds"])
        info["training"][name] = result
    return models, info
