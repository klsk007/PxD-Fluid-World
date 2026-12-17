"""Matched-trial dual pressure acceleration for a transient inverse problem."""

from collections import defaultdict
from dataclasses import asdict
from math import isfinite
from time import perf_counter

import torch

from pxd_fluid_world import (
    PhysicalProbeSpec,
    V5AssimilationConfig,
    condition_vector,
    differentiable_obstacle_alpha,
    make_tube_domain,
    rollout_v5,
)
from pxd_fluid_world.insitu_predictor import DualInSituAdjointAccelerator

INITIAL = (0.29, 0.465, 0.087, 0.92, 0.0014)
TARGET = (0.325, 0.503, 0.106, 1.06, 0.0019)
SCALES = (0.04, 0.04, 0.025, 0.15, 0.0005)
PROBES = PhysicalProbeSpec(
    tuple((x, y) for x in (0.17, 0.48, 0.61, 0.78) for y in (0.31, 0.45, 0.57, 0.69))
)


def _predict(solver, params, config, horizon):
    cx, cy, radius, speed, viscosity = params.unbind()
    grid = solver.grid
    alpha = differentiable_obstacle_alpha(grid, cx, cy, radius, alpha_min=config.alpha_min)
    cond = condition_vector(speed, 1, viscosity, grid)
    velocity = rollout_v5(grid, alpha, cond, horizon, config, solver=solver)
    return PROBES.sample(velocity, grid)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run(solver, config, horizon, trials, data, path):
    """Replay identical optimizer inputs while charging every method for each update."""
    device = data.device
    initial, scales = data.new_tensor(INITIAL), data.new_tensor(SCALES)
    theta = torch.zeros_like(initial, requires_grad=True)
    # Warm the shared PDE kernels and capture PCG graphs; no history or training.
    pred = _predict(solver, initial + theta * scales, config, horizon)
    torch.autograd.grad(pred.square().sum(), theta)
    row = defaultdict(list)
    gradients = []
    for step in range(trials):
        if solver.strategy == "cold":
            path.append(theta.detach().clone())
        else:
            with torch.no_grad():
                theta.copy_(path[step])
        _sync(device)
        start = perf_counter()
        if step == 0:
            optimizer = torch.optim.Adam([theta], lr=0.08)
        optimizer.zero_grad(set_to_none=True)
        with solver.trial() as counts:
            prediction = _predict(solver, initial + theta * scales, config, horizon)
            # A fixed observation standard deviation of 0.01 keeps adjoint RHS
            # well above the absolute double-precision stopping floor.
            loss = ((prediction - data) / 0.01).square().mean()
            loss.backward()
        optimizer.step()
        _sync(device)
        row["total_ms"].append(1000 * (perf_counter() - start))
        gradients.append(theta.grad.detach())
        row["loss"].append(loss.item())
        for field, value in asdict(counts).items():
            row[field].append(value)
        timing = solver.timings
        row["forward_ms"].append(timing["primary_pcg_ms"] + timing["refinement_ms"])
        row["adjoint_ms"].append(timing["adjoint_pcg_ms"])
        row["setup_ms"].append(timing["mg_setup_ms"])
        for field in ("infer_ms", "safeguard_ms", "train_ms"):
            row[field].append(timing[field])
        row["graph_replays"].append(solver.graph_replays)
    row["wall_ms"] = sum(row["total_ms"])
    row["solver_ms"] = sum(sum(row[f"{key}_ms"]) for key in ("forward", "adjoint", "setup"))
    row["final_params"] = (initial + theta.detach() * scales).tolist()
    return dict(row), torch.stack(gradients)


def _case(n, device, trials, horizon):
    grid = make_tube_domain(n, n, lx=1).to(device)
    cfg = V5AssimilationConfig(
        dt=0.16 / n, checkpoint_steps=0, advection_scheme="upwind", horizon_schedule=(horizon,)
    )
    opts = dict(check_interval=4, nu=2, cuda_graphs=True, profile=True)
    cold = DualInSituAdjointAccelerator(grid, strategy="cold", **opts)
    target = torch.tensor(TARGET, device=device, dtype=torch.double)
    data = _predict(cold, target, cfg, horizon)
    # Resolve any one-time lazy framework imports before the timed optimizer.
    torch.optim.Adam([torch.zeros_like(target, requires_grad=True)])
    rows, path = {}, []
    for name in ("cold", "prev", "xl", "dual"):
        solver = (
            cold if name == "cold" else DualInSituAdjointAccelerator(grid, strategy=name, **opts)
        )
        row, gradients = _run(solver, cfg, horizon, trials, data, path)
        rows[name] = row
        if name == "cold":
            reference = gradients
        relative = (gradients - reference).norm(dim=-1) / reference.norm(dim=-1)
        peak = relative.max().item()
        if not isfinite(peak) or peak >= 1e-8:
            raise RuntimeError(f"{n=} {name}: gradient discrepancy {peak:g}")
        row["gradients"] = gradients.tolist()
        row["gradient_rel_error"] = relative.tolist()
        row["max_gradient_rel_error"] = peak
        row["classical_speedup"] = rows["cold"]["solver_ms"] / row["solver_ms"]
        row["effective_speedup"] = rows["cold"]["wall_ms"] / row["wall_ms"]
        for side in ("forward", "adjoint"):
            key = f"{side}_iters"
            ratio = sum(row[key]) / sum(rows["cold"][key])
            row[f"{side}_reduction_pct"] = 100 * (1 - ratio)
            attempts = sum(row[f"{side}_attempts"])
            accepted = sum(row[f"{side}_accepted"])
            row[f"{side}_acceptance_pct"] = 100 * accepted / attempts if attempts else None
        print(
            f"4D-Var {n} {name} gradient error {peak:.2g}, "
            f"effective {row['effective_speedup']:.3f}x",
            flush=True,
        )
    return dict(
        n=n,
        dt=cfg.dt,
        methods=rows,
        theta=torch.stack(path).tolist(),
        fastest=min(rows, key=lambda name: rows[name]["wall_ms"]),
    )


@torch.inference_mode(False)
@torch.enable_grad()
def run_dual(device, *, sizes=(64, 128), trials=40, horizon=3):
    """Forty Adam updates on a shared path with both trial directions accelerated."""
    device = torch.device(device)
    return dict(
        trials=trials,
        horizon=horizon,
        probes=PROBES.locations,
        initial=INITIAL,
        target=TARGET,
        scales=SCALES,
        method="V5 Brinkman IMEX-RK2, upwind, harmonic MG, FP64, unit square. "
        "Matched synthetic observations. Parameters (cx,cy,r,U,mu) = initial + theta*scales. "
        "Adam lr=0.08, MSE / 0.01^2. All gradients evaluated at Cold trial coordinates. "
        "Every method runs its own Adam updates. One projected initial state plus two solves "
        "per time step. nu=2, PCG block size 4. Forward counts include flux refinement. "
        "Classical times include PCG and setup. Wall includes history, training, safeguards, "
        "all PDE/gradient work and Adam. Excludes common data generation, cold kernel warmup/"
        "graph capture, matching path inputs and validation. Dual uses six online radial "
        "basis pairs per stage and direction, ridge=1e-4. Acceptance counts attempted "
        "proposals from the third trial onward.",
        cases=[_case(n, device, trials, horizon) for n in sizes],
    )
