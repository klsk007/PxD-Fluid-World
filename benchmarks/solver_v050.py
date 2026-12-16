"""Orthogonal cold, previous-pressure and XL starts on identical MAC input sequences."""

from statistics import mean
from time import perf_counter

import torch

from inverse_v040 import centers, shapes
from pxd_fluid_world import MaskedEllipticSCF, MaskedMACGrid, XLSCFState
from solver_v020 import synchronize


def _sequence(n, device, steps):
    """Smoothly varying provisional fluxes. Each method gets bitwise identical inputs."""
    node = torch.arange(n + 1, dtype=torch.double, device=device) / n
    cell = node[:-1] + 0.5 / n
    for t in range(steps):
        phase = 0.03 * t
        u = 1 + 0.12 * (5 * node[:, None] + phase).sin() * (9 * cell).cos()
        v = 0.1 * (7 * cell[:, None] - phase).sin() * (8 * node).sin()
        yield u.requires_grad_(), v.requires_grad_()


def _timed(solver, frames, alpha, start, cache):
    grid = solver.grid
    device = grid.device
    history, previous = XLSCFState(), None
    flux = grid.boundary_flux(alpha.new_tensor(1.0))
    iters, refine, backward, div, outputs = [], [], [], [], []
    solver.reset_timings()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    t0 = perf_counter()
    plan = solver.prepare(alpha) if cache else None
    for state in frames:
        guess = history.step_predict() if start == "XL" else previous if start == "Warm-1" else None
        out, pressure = solver.project(state, flux, alpha, guess, plan=plan)
        if start == "XL":
            history.update(pressure)
        previous = pressure.detach()
        loss = sum(x.square().mean() for x in out)
        gradients = torch.autograd.grad(loss, (*state, alpha))
        outputs.extend(x.detach() for x in (*out, *gradients))
        div.append(grid.divergence(tuple(x.detach() for x in out)).abs().amax())
        iters.append(solver.last_iters)
        refine.append(solver.last_refinement_iters)
        backward.append(solver.last_adjoint_iters)
    synchronize(device)
    elapsed = 1e3 * (perf_counter() - t0)
    peak = (
        (torch.cuda.max_memory_allocated(device) - base) / 2**20 if device.type == "cuda" else None
    )
    row = dict(
        start=start,
        preconditioner=solver.preconditioner,
        cached=cache,
        iters=iters,
        mean_iters=mean(iters),
        refinement_iters=refine,
        adjoint_iters=backward,
        peak_mem_MiB=peak,
        total_ms=elapsed,
        peak_divergence=max(torch.stack(div).tolist()),
        setups=solver.setup_count,
        mg_setups=solver.mg_setup_count,
        graph_replays=solver.graph_replays,
        **solver.timings,
    )
    return row, outputs


def check_replay(device):
    """Compare changing plans and their adjoints to independent eager solves."""
    n = 64
    grid = MaskedMACGrid(n, n, name="tube", fluid_mask=~shapes(n)["L"]).to(device)
    options = dict(preconditioner="multigrid", face_average="harmonic")
    replay = MaskedEllipticSCF(grid, cuda_graphs=True, **options)
    eager = MaskedEllipticSCF(grid, **options)
    frames = list(_sequence(n, device, 2))
    error = 0
    for contrast in (0.05, 0.8):
        a = torch.linspace(contrast, 1, n * n, device=device, dtype=torch.double)
        alpha = a.reshape(n, n).requires_grad_()
        _, pred = _timed(replay, frames, alpha, "Warm-1", True)
        _, ref = _timed(eager, frames, alpha, "Warm-1", False)
        torch.testing.assert_close(pred, ref, rtol=1e-9, atol=1e-11)
        error = max(error, max((x - y).abs().max().item() for x, y in zip(pred, ref)))
    return dict(max_abs_delta=error, last_trial_blocks=replay.graph_replays)


def run_solver(device, fast=False):
    steps = 3 if fast else 6
    report = dict(
        steps=steps,
        replay_check=check_replay(device) if not fast else None,
        nu=2,
        check_interval=8,
        dtype="float64",
        cases=[],
        description="Totals per sequence including the first cold solve. Timers synchronize at "
        "each component. Unit scalar or 100:1 circular inclusion in the fluid. "
        "Peak incremental live allocation excludes warmup and fixed inputs.",
    )
    for n in (16, 32) if fast else (64, 128, 256):
        frames = list(_sequence(n, device, steps))
        x, y = centers(n)
        patch = (x - 0.78).square() + (y - 0.51).square() < 0.127**2
        for shape, mask in shapes(n).items():
            grid = MaskedMACGrid(n, n, name="tube", fluid_mask=~mask).to(device)
            for contrast in ("uniform", "variable"):
                a = (
                    torch.tensor(1.0, dtype=torch.double)
                    if contrast == "uniform"
                    else 1 - 0.99 * patch.double()
                )
                alpha = a.to(device).requires_grad_()
                case = dict(n=n, shape=shape, alpha=contrast, rows=[])
                reference = None
                for pc in ("jacobi", "multigrid"):
                    solver = MaskedEllipticSCF(
                        grid, preconditioner=pc, profile=True, nu=2, cuda_graphs=not fast
                    )
                    plan = solver.prepare(alpha)
                    if pc == "multigrid":
                        case["levels"] = plan.level_shapes
                    # Warm both forward and implicit backward before any timings.
                    _timed(solver, frames[:1], alpha, "Cold", True)
                    for start in ("Cold", "Warm-1", "XL"):
                        for cache in (True, False) if pc == "multigrid" else (True,):
                            row, out = _timed(solver, frames, alpha, start, cache)
                            if reference is None:
                                reference = out
                            row["max_field_or_gradient_delta"] = (
                                torch.stack([(x - y).abs().max() for x, y in zip(reference, out)])
                                .max()
                                .item()
                            )
                            case["rows"].append(row)
                print(
                    n,
                    shape,
                    contrast,
                    "primary iterations",
                    [round(r["mean_iters"], 2) for r in case["rows"] if r["cached"]],
                    flush=True,
                )
                report["cases"].append(case)
    return report
