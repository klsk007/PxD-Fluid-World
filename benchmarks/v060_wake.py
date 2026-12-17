"""Matched BDF right-hand sides for the five cylinder starts and inflow change."""

import math
from dataclasses import asdict
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from pxd_fluid_world import condition_vector, mac_to_collocated, make_cylinder_domain
from pxd_fluid_world.implicit_pimple import (
    BDFHistory,
    ImplicitPIMPLEConfig,
    ImplicitPIMPLESolver,
    PIMPLEConvergenceError,
    XLGuess,
    linear_guess,
)
from pxd_fluid_world.insitu_predictor import (
    InSituPredictorConfig,
    InSituVelocityPressurePredictor,
    InSituStepRecord,
)


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return 1e3 * perf_counter()


def _frequency(signal):
    """Sub-step rising mean crossings. Reject noise and insufficient records."""
    s = np.asarray(signal)
    s = s - s.mean()
    i = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    crossings = i - s[i] / (s[i + 1] - s[i])
    periods = np.diff(crossings)
    if len(periods) and s.std() > 1e-4:
        return float(periods.mean()), periods.tolist()
    return None, []


def _peak(u):
    return float(mac_to_collocated(u).abs().sum(0).max())


def _probe(u, d):
    return float(u[1][u[1].shape[0] // 4 + 2 * d, u[1].shape[0] // 4])


def _grid(device, nx, d):
    h = nx // 2
    g = make_cylinder_domain(nx, h, nx, h, nx / 4, h / 2, d / 2)
    y = (torch.arange(h, dtype=torch.double) + 0.5) / h
    profile = y * (1 - y)
    return g.with_profile(profile / profile.mean()).to(device)


def _cond(g, speed, nu):
    amp = torch.tensor(speed, device=g.device, dtype=torch.double)
    return condition_vector(amp, 1.0, nu, g)


def _spin(solver, d, re, fast):
    g = solver.grid
    cond = _cond(g, 1.0, d / re)
    x, y = g.zeros(dtype=torch.double)
    x[:] = g.profile
    # A single transverse pulse breaks reflection symmetry. No forcing later.
    i, j = torch.meshgrid(
        torch.arange(g.nx, device=g.device), torch.arange(g.ny + 1, device=g.device), indexing="ij"
    )
    y[:] = 0.55 * torch.exp(-((i - g.nx / 4 - 1.5 * d) ** 2 + (j - g.ny / 2) ** 2) / (0.6 * d) ** 2)
    u, p = solver.scf.project((x, y), plan=solver.plan)
    state, old = (u, torch.zeros_like(p)), None
    dt = min(2.5, d / 6)
    steps = 3 if fast else math.ceil(40 * d / dt)
    values, peaks = [], []
    for step in range(steps):
        rhs = BDFHistory(state[0], old[0] if old else None)
        new, _ = solver.solve(linear_guess(state, old), rhs, dt, cond)
        old, state = state, new
        values.append(_probe(state[0], d))
        peaks.append(_peak(state[0]))
        if (step + 1) % 60 == 0:
            print("Spin", g.nx, re, step + 1, round(np.std(values[-60:]), 4), flush=True)
    period, intervals = _frequency(values[steps // 2 :])
    return state, dict(
        steps=steps,
        dt=dt,
        probe=values,
        period_steps=period,
        intervals=intervals,
        peak=max(peaks[steps // 2 :]),
    )


def _stats(row, base, period, shift):
    row["outer_mean"] = mean(row["outer"])
    row["outer_reduction_pct"] = 100 * (1 - sum(row["outer"]) / max(1, sum(base["outer"])))
    row["classical_speedup"] = sum(base["solver_ms"]) / sum(row["solver_ms"])
    row["effective_speedup"] = sum(base["wall_ms"]) / sum(row["wall_ms"])
    # Sustained break-even through the end of the timed record.
    delta = np.cumsum(base["wall_ms"]) - np.cumsum(row["wall_ms"])
    losses = np.flatnonzero(delta <= 0)
    step = int(losses[-1]) + 2 if losses.size else 1
    row["amortization_steps"] = step if step <= len(delta) else None
    row["amortization_cycles"] = step / period if period and step <= len(delta) else None

    def acceptance(i, j):
        a = [x for x in row["accepted"][i:j] if x is not None]
        return 100 * mean(a) if a else None

    row["acceptance_pct"] = acceptance(0, None)
    if shift:
        a, b = shift
        row["phases"] = {
            key: dict(
                outer_mean=mean(row["outer"][i:j]),
                acceptance_pct=acceptance(i, j),
                effective_speedup=sum(base["wall_ms"][i:j]) / sum(row["wall_ms"][i:j]),
            )
            for key, i, j in (("before", 0, a), ("during", a, b), ("after", b, None))
        }


def _curl(g, vel, d):
    u, v = mac_to_collocated(vel)
    curl = d * (torch.gradient(v, dim=0)[0] - torch.gradient(u, dim=1)[0])
    return [
        [round(x, 7) if math.isfinite(x) else None for x in line]
        for line in curl.masked_fill(~g.fluid_mask, torch.nan).tolist()
    ]


def _case(solver, d, re, cfl, initial, spin, fast=False, change=False):
    g = solver.grid
    # Small timesteps need longer records to resolve repeat crossings.
    # Round up to at least 2.25 measured spin-up periods, with a
    # conservative 6 D/U per cycle if spin-up lacks two rising crossings.
    period_time = (spin["period_steps"] or 6 * d / spin["dt"]) * spin["dt"]
    steps = 120 if change else max(120, math.ceil(2.25 * period_time * spin["peak"] / cfl))
    speeds = [1.0] * (16 if fast else steps)
    shift = None
    names = ("prev", "linear", "xl", "insitu_ml", "oracle")
    if change:
        names = ("prev", "xl", "frozen", "insitu_ml")
        start, stop = (8, 11) if fast else (50, 66)
        shift = [start, stop]
        for i in range(start, len(speeds)):
            ramp = min(1.0, (i + 1 - start) / 5)
            speeds[i] += ramp * (0.60 + 0.12 * math.sin(2 * math.pi * (i - start) / 24))
    dt = cfl / (spin["peak"] * max(speeds))
    rows, trajectory, peaks, probe = {}, [], [], []
    case = dict(
        nx=g.nx,
        ny=g.ny,
        d=d,
        re=re,
        cfl=cfl,
        dt=dt,
        inflow=speeds,
        shift=shift,
        methods=rows,
        probe=probe,
        realized_cfl=peaks,
        levels=solver.plan.level_shapes,
        spin_peak=spin["peak"],
    )
    if change:
        case["vorticity"] = {}
    for name in names:
        row = dict(
            outer=[],
            pcg=[],
            wall_ms=[],
            solver_ms=[],
            accepted=[],
            infer_ms=[],
            safeguard_ms=[],
            train_ms=[],
            loss=[],
            max_du=0.0,
            max_dp=0.0,
            max_div=0.0,
            max_mom=0.0,
            restarts=[],
        )
        rows[name] = row
        old, prev = None, initial
        for i, speed in enumerate(speeds):
            # All strategies solve exactly the same BDF system. Only the oracle
            # may inspect the not-yet-solved state. Each method retains its own
            # guesses, targets and converged predictor history.
            last = trajectory[i - 1] if i else initial
            older = trajectory[i - 2] if i >= 2 else initial
            rhs = BDFHistory(last[0], older[0] if i else None)
            cond = _cond(g, speed, d / re)
            flux = g.boundary_flux(cond[0])
            t0 = _clock(g.device)
            if i == 0:
                xl = XLGuess(omega_sq=1.6) if name == "xl" else None
                net = (
                    InSituVelocityPressurePredictor(g) if name in ("insitu_ml", "frozen") else None
                )
            rec = InSituStepRecord()
            guess = prev
            if name == "oracle":
                guess = trajectory[i]
            elif xl:
                guess = xl.predict(prev)
            elif name == "linear":
                guess = linear_guess(prev, old)
            elif net:

                def residual(u, p):
                    return solver.evaluate_residuals(u, p, rhs, dt, cond, g)

                guess, rec = net.predict(
                    prev, residual, speed - (speeds[i - 1] if i else 1.0), flux
                )
            t1 = _clock(g.device)
            extra_outer = extra_pcg = 0
            try:
                new, diag = solver.solve(guess, rhs, dt, cond)
            except PIMPLEConvergenceError as error:
                if name in ("prev", "oracle"):
                    raise
                row["restarts"].append(i)
                extra_outer, extra_pcg = error.outer_iters, error.pressure_iters
                new, diag = solver.solve(prev, rhs, dt, cond)
            t2 = _clock(g.device)
            if net:
                net.observe(new, train=name != "frozen" or i < shift[0])
            old, prev = prev, new
            t3 = _clock(g.device)
            row["solver_ms"].append(t2 - t1)
            row["wall_ms"].append(t3 - t0)
            row["outer"].append(diag.outer_iters + extra_outer)
            row["pcg"].append(diag.pressure_iters + extra_pcg)
            row["accepted"].append(rec.accepted if rec.attempted else None)
            for key in ("infer_ms", "safeguard_ms", "train_ms", "loss"):
                row[key].append(getattr(rec, key))
            row["max_div"] = max(row["max_div"], diag.continuity)
            row["max_mom"] = max(row["max_mom"], diag.momentum)
            if name == "prev":
                trajectory.append(new)
                probe.append(_probe(new[0], d))
                peaks.append(dt * _peak(new[0]))
            else:
                u, p = trajectory[i]
                du = max(float((x - y).abs().max()) for x, y in zip(new[0], u))
                row["max_du"] = max(row["max_du"], du)
                row["max_dp"] = max(row["max_dp"], float((p - new[1]).abs().max()))
        if name == "prev":
            period, intervals = _frequency(probe)
            case.update(
                period_steps=period if not change else None,
                intervals=intervals,
                strouhal=d / (period * dt) if period and not change else None,
            )
        if net:
            row["updates"] = net.updates
            row["parameters"] = sum(p.numel() for p in net.model.parameters())
        if change and name in ("prev", "insitu_ml"):
            case["vorticity"][name] = _curl(g, prev[0], d)
        _stats(row, rows["prev"], case["period_steps"], shift)
        print(
            g.nx,
            re,
            cfl,
            name,
            round(row["outer_mean"], 2),
            round(sum(row["wall_ms"]) / 1000, 2),
            row["acceptance_pct"],
            row["max_du"],
            row["max_dp"],
            flush=True,
        )
        if row["max_du"] >= 1e-6 or row["max_dp"] >= 1e-5 or row["max_div"] >= 1e-11:
            raise RuntimeError("Converged field mismatch")
    return case


def run_wakes(report, device, fast, save):
    cfg = ImplicitPIMPLEConfig(mom_tol=1e-10, inner_iters=24, history=12)
    report.update(implicit=asdict(cfg), online=asdict(InSituPredictorConfig()), spinup={}, exp1=[])
    # Resolve lazy framework imports. No trajectory samples or optimizer updates.
    torch.optim.Adam([torch.zeros(1, device=device, requires_grad=True)])
    for nx in (32,) if fast else (128, 256):
        d = max(4, 3 * nx // 32)
        solver = ImplicitPIMPLESolver(_grid(device, nx, d), cfg)
        for re in (100,) if fast else (50, 100, 150):
            initial, spin = _spin(solver, d, re, fast)
            report["spinup"][f"{nx}_{re}"] = spin
            for cfl in (5,) if fast else (1, 3, 5, 10):
                report["exp1"].append(_case(solver, d, re, cfl, initial, spin, fast))
                save()
    nx = 32 if fast else 128
    d = max(4, 3 * nx // 32)
    solver = ImplicitPIMPLESolver(_grid(device, nx, d), cfg)
    initial, spin = _spin(solver, d, 80, fast)
    report["spinup"][f"{nx}_80"] = spin
    report["exp2"] = _case(solver, d, 80, 5, initial, spin, fast, True)
    save()
