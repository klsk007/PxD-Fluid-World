"""Train both permeability-conditioned adjoints and evaluate the same held-out data."""

from math import cos, sin
from random import Random
from time import perf_counter
from pathlib import Path

import torch

from pxd_fluid_world import (
    LongHorizon4DVarConfig,
    MaskedMACGrid,
    NS2DConfig,
    NS2DOracle,
    PxDFluidWorldModelV4,
    UnconstrainedFluidBaselineV4,
    condition_vector,
    invert_long_horizon_vortex_4dvar,
    mac_to_collocated,
    make_tube_domain,
)
from pxd_fluid_world.inverse_sensors import restrict_mac

from inverse_v040 import SEED, SITES, case_record, centers, digest, generate, score, settings


def holdouts(n):
    x, y = centers(n)
    u, v = x - 0.304, y - 0.50
    return {
        "disk": ((x - 0.304).square() + (y - 0.447).square() < 0.087**2, 0.96, 0.0015),
        "bar": ((abs(u + 0.16 * v) < 0.052) & (abs(v - 0.16 * u) < 0.145), 1.07, 0.0019),
        "L": (
            (x >= 0.255) & (x < 0.566) & (y >= 0.333) & (y < 0.659) & ((x < 0.35) | (y < 0.423)),
            1.02,
            0.0012,
        ),
        "twins": (
            ((x - 0.308).square() + (y - 0.432).square() < 0.075**2)
            | ((x - 0.549).square() + (y - 0.565).square() < 0.071**2),
            0.94,
            0.0017,
        ),
    }


def random_geometries(n, count, held_out):
    rng = Random(SEED)
    rand = rng.uniform
    x, y = centers(n)
    seen = {digest(m) for m, _, _ in held_out.values()}
    for idx in range(count):
        family = ("ellipse", "bar", "L", "twins")[idx % 4]
        cx, cy = rand(0.255, 0.428), rand(0.37, 0.63)
        a, b, angle = rand(0.052, 0.106), rand(0.064, 0.14), rand(-0.47, 0.47)
        u = (x - cx) * cos(angle) + (y - cy) * sin(angle)
        v = (y - cy) * cos(angle) - (x - cx) * sin(angle)
        if family == "ellipse":
            mask = (u / a).square() + (v / b).square() <= 1
        elif family == "bar":
            mask = (abs(u) < a) & (abs(v) < b)
        elif family == "L":
            mask = (u > -a) & (u < 2.8 * a) & (v > -1.5 * b) & (v < 1.5 * b)
            mask &= (u < 0.28 * a) | (v < -0.52 * b)
        else:
            mask = u.square() + v.square() < a**2
            mask |= (u - 0.24).square() + (v - 0.085).square() < (0.7 * b) ** 2
        key = digest(mask)
        if key in seen:
            raise ValueError("duplicate training or held-out mask")
        seen.add(key)
        yield family, mask, rand(0.85, 1.15), rand(0.001, 0.0022), key


@torch.no_grad()
def training_data(grid, steps, dt, held_out, count):
    device, n = grid.device, grid.nx
    records, inputs, media, targets = [], [], [], []
    oracle = NS2DOracle(
        NS2DConfig(dt=dt / 2, preconditioner="multigrid", advection_scheme="legacy")
    )
    for family, mask, speed, mu, key in random_geometries(n * 2, count, held_out):
        fine = MaskedMACGrid(n * 2, n * 2, name="tube", fluid_mask=~mask).to(device)
        cond = condition_vector(*torch.tensor([speed, 1, mu], dtype=torch.double), fine)
        initial = oracle.initial_state(cond, fine)
        states = oracle.rollout(initial, cond, fine, steps * 2)
        frames = restrict_mac(tuple(v[1::2] for v in states), 2)
        targets.append(mac_to_collocated(frames))
        media.append(1 - 0.99 * mask.to(device).double().reshape(n, 2, n, 2).mean((1, 3)))
        inputs.append(cond)
        records.append(dict(family=family, mask_sha256=key, u_in=speed, mu=mu))
        if len(records) % 4 == 0:
            print("sharp training cases", len(records), flush=True)
    return records, torch.stack(inputs), torch.stack(media), torch.stack(targets)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(model, name, grid, data, dt, fast):
    _, conds, media, targets = data
    device, n = grid.device, grid.nx
    steps, batch = targets.shape[1], 2 if fast else 6
    stages = [(1, 1), (steps, 1)] if fast else [(1, 96), (2, 64), (steps, 48)]
    updates = sum(c for _, c in stages)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=0.00006)
    rng = torch.Generator().manual_seed(SEED)
    history = []
    sync(device)
    start = perf_counter()
    model.train()
    for horizon, count in stages:
        for _ in range(count):
            ids = torch.randint(len(media), (batch,), generator=rng).to(device)
            cond, alpha = conds[ids], media[ids]
            plug = cond[:, 0, None, None].expand(batch, n + 1, n), alpha.new_zeros(batch, n, n + 1)
            optimizer.zero_grad(set_to_none=True)
            velocity = model.rollout(plug, cond, grid, horizon, dt, alpha=alpha)
            error = mac_to_collocated(velocity) - targets[ids, :horizon]
            loss = error.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            history.append(loss.detach())
        print(name, "training", len(history), float(history[-1]), flush=True)
    sync(device)
    elapsed = perf_counter() - start
    model.eval().requires_grad_(False)
    if not fast:
        Path("checkpoints").mkdir(exist_ok=True)
        torch.save(model.state_dict(), f"checkpoints/v040_{name.replace(' ', '_')}.pt")
    return dict(
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=elapsed,
        stages=stages,
        batch_size=batch,
        updates=updates,
        loss_history=torch.stack(history).tolist(),
    )


def run_comparison(device, fast=False):
    n, steps, cases = (16, 2, 4) if fast else (64, 4, 36)
    grid = make_tube_domain(n, n, lx=1).to(device)
    fine_grid = make_tube_domain(2 * n, 2 * n, lx=1).to(device)
    dt, sigma = 0.17 / n, 0.002
    spec = settings(n, steps, dt, 2, SITES, [steps])
    held_out = holdouts(n * 2)
    start = perf_counter()
    data = training_data(grid, steps, dt, held_out, cases)
    sync(device)
    spec["training_data_seconds"] = perf_counter() - start
    spec["train_cases"] = data[0]
    torch.manual_seed(SEED)
    kwargs = dict(channels=6, modes=2) if fast else dict(channels=24, modes=4)
    spec["architecture"] = kwargs
    models = {
        "PxD": PxDFluidWorldModelV4(**kwargs).to(device),
        "No SCF": UnconstrainedFluidBaselineV4(**kwargs).to(device),
    }
    models["No SCF"].load_state_dict(models["PxD"].state_dict())
    spec["training"] = {k: train(m, k, grid, data, dt, fast) for k, m in models.items()}
    for i, (name, (mask, speed, mu)) in enumerate(held_out.items()):
        truth = generate(mask, speed, mu, device, steps, dt, 2, SITES, sigma, SEED + i)
        case = case_record(name, speed, mu, truth, [steps])
        case["noise_seed"] = SEED + i
        for method, model in {"PDE": None, **models}.items():
            factor = 2 if method == "PDE" else 1
            cfg = LongHorizon4DVarConfig(
                dt=dt,
                horizon_schedule=(steps,),
                iterations=(2 if fast else 48,),
                checkpoint_steps=0,
                substeps=factor,
                pixel_factor=factor,
                initial_u_in=1.0,
                initial_mu=0.0016,
                alpha_min=0.01,
                lr=1.0,
                condition_lr=0.014,
                tv_weight=0.06,
                sparse_weight=0.006,
                binary_weight=0.1,
            )
            result = invert_long_horizon_vortex_4dvar(
                fine_grid if method == "PDE" else grid,
                SITES,
                truth.observations,
                config=cfg,
                model=model,
            )
            row = score(result, truth, [steps], case, cfg, sigma, method)
            row["speedup"] = case["fits"][0]["seconds"] / row["seconds"]
        spec["cases"].append(case)
    return spec
