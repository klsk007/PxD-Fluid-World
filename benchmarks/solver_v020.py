"""Paired projection timings on the same evolving perturbed cylinder wake."""

from time import perf_counter

import torch

from pxd_fluid_world.elliptic_scf import MaskedEllipticSCF, XLSCFState
from pxd_fluid_world.geometry import make_cylinder_domain
from pxd_fluid_world.oracle_ns2d import NS2DConfig, NS2DOracle


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cylinder(n, steps, device):
    # Seed alternating vortices downstream to break reflection symmetry.
    grid = make_cylinder_domain(n, n, cx=0.4, radius=0.12).to(device)
    x = torch.arange(n + 1, dtype=torch.float64, device=device)[:, None] * grid.dx
    y = torch.arange(n + 1, dtype=torch.float64, device=device) * grid.dy
    psi = y.expand(n + 1, n + 1)
    for i in range(5):
        sign = (-1) ** i
        r2 = (x - 0.65 - i * 0.27).square() + (y - 0.5 - sign * 0.075).square()
        psi = psi + 0.022 * sign * torch.exp(-r2 / 0.013)
    initial = psi.diff(dim=-1) / grid.dy, -psi.diff(dim=-2) / grid.dx
    speed, nu, dt = psi.new_tensor(1.0), psi.new_tensor(0.0012), 0.24 / n
    flux = grid.boundary_flux(speed)
    oracle = NS2DOracle(NS2DConfig(upwind_fraction=0.15))
    history, previous = XLSCFState(), None
    methods = {
        name: MaskedEllipticSCF(grid, preconditioner="multigrid" if name == "xl" else "jacobi")
        for name in ("cold", "warm", "xl")
    }
    records = {}
    for name, solver in methods.items():
        records[name] = dict(primary=[], refinement=[], iterations=[], ms=[], max_divergence=0.0)
        state, _ = solver.project(initial, flux)
    max_delta = 0.0
    for i in range(steps):
        du, dv = oracle._rhs(state, grid, speed, nu)
        tentative = state[0] + dt * du, state[1] + dt * dv
        # Rotate timing order. Only cold Jacobi advances the common state.
        order = list(methods)
        order = order[i % 3 :] + order[: i % 3]
        predictions = {}
        for name in order:
            solver, row = methods[name], records[name]
            synchronize(device)
            start = perf_counter()
            guess = history.step_predict() if name == "xl" else previous if name == "warm" else None
            pred, impulse = solver.project(tentative, flux, p_init=guess)
            if name == "xl":
                history.update(impulse)
            elif name == "warm":
                previous = impulse
            synchronize(device)
            row["ms"].append(1000 * (perf_counter() - start))
            row["primary"].append(solver.last_iters)
            row["refinement"].append(solver.last_refinement_iters)
            row["iterations"].append(solver.last_iters + solver.last_refinement_iters)
            row["max_divergence"] = max(
                row["max_divergence"], grid.divergence(pred).abs().max().item()
            )
            predictions[name] = pred
        state = predictions["cold"]
        for name in ("warm", "xl"):
            for a, b in zip(predictions[name], state):
                max_delta = max(max_delta, (a - b).abs().max().item())
        if (i + 1) % 10 == 0:
            print(f"Solver {n}x{n}: {i + 1}/{steps}", flush=True)
    for name, row in records.items():
        row["mean_iters"] = sum(row["iterations"]) / steps
        row["mean_ms"] = sum(row["ms"]) / steps
        row["speedup_vs_cold"] = records["cold"]["mean_ms"] / row["mean_ms"]
        print(n, name, row["mean_iters"], row["mean_ms"], flush=True)
    return dict(
        methods=records,
        dt=dt,
        steps=steps,
        max_velocity_difference=max_delta,
        flow="Re_D=200, seeded alternating wake, projected Euler, donor fraction 0.15",
        timing="float64, synchronized wall time, excludes warmup, includes refinement",
    )


@torch.no_grad()
def run_solver(device, fast=False):
    return {
        str(n): cylinder(n, 3 if fast else 50, device) for n in ((12, 16) if fast else (64, 128))
    }
