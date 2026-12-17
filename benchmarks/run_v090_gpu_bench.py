"""Reproduce v0.9 on a dedicated L40. Run from the project root with PYTHONPATH=src."""

import argparse
import json
import os
import platform
import socket
import sys
import threading
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

if socket.gethostname().split(".")[0].startswith("login"):
    sys.exit("Submit this benchmark via jsub on an L40 compute node")

import torch
from torch.nn import functional as F

from pxd_fluid_world import __version__
from pxd_fluid_world.turb3d._tomography3d import _objective, invert_freeform_3d_obstacle
from pxd_fluid_world.turb3d.elliptic_scf_3d import MaskedEllipticSCF3D
from pxd_fluid_world.turb3d.geom3d import SPHERE_RADIUS, Obstacle3DDNS, cell_velocity, sdf3d
from pxd_fluid_world.turb3d.geom_latent_world_3d import (
    PxD3DGeomLatentWorldModel,
    Unconstrained3DGeomBaseline,
)
from run_v030_gpu_bench import GPUWatch


SHAPE = (128, 96, 96)
NAMES = ("sphere", "elbow", "torus", "array")
NU = 0.0014
DT = 0.008
FP = torch.float64


def now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def array(t, digits=6):
    return t.detach().cpu().numpy().round(digits).tolist()


def gradient_audit(device, n):
    """Boundary perturbations preserve global compatibility at both FD endpoints."""
    phi = sdf3d("torus", (n,) * 3, device=device, dtype=FP)
    solver = MaskedEllipticSCF3D(phi > 0, 1 / n)
    vel = [torch.randn(m.shape, device=device, dtype=FP) * 0.15 for m in solver.faces]
    vel[0][0] = vel[0][-1] = 1.0
    alpha = torch.rand_like(phi) * 0.7 + 0.15
    params = [t.requires_grad_() for t in (*vel, alpha)]
    weights = [torch.randn_like(t) for t in params]

    def objective(*x):
        result = solver.project(*x[:3], plan=solver.prepare(x[3]))
        return sum((q * h).sum() for q, h in zip(result, weights))

    grads = torch.autograd.grad(objective(*params), params)
    checks = {}
    eps = 2.0e-5
    with torch.no_grad():
        for i, name in enumerate(("u", "v", "w", "alpha", "boundary_flux")):
            k = i if i < 4 else 0
            d = torch.randn_like(params[k])
            if i == 0:
                d[0] = d[-1] = 0
            elif i == 4:
                d[1:-1] = 0
                d[-1] = d[0]
            elif i == 3:
                d *= 0.15

            def evaluate(step):
                x = list(params)
                x[k] = x[k] + step * d
                return objective(*x)

            fd = float((evaluate(eps) - evaluate(-eps)) / (2 * eps))
            adj = float((d * grads[k]).sum())
            checks[name] = dict(
                fd=fd, implicit=adj, relative_error=abs(adj - fd) / max(abs(fd), 1e-30)
            )
    return dict(
        n=n,
        epsilon=eps,
        checks=checks,
        passed=all(row["relative_error"] < 1.0e-6 for row in checks.values()),
    )


@torch.no_grad()
def scaling(report, device, smoke, save):
    shapes = [(16,) * 3] if smoke else [(32,) * 3, (64,) * 3, SHAPE]
    repeats = 1 if smoke else 3
    rows = report["scaling"] = []
    for shape in shapes:
        for name in ("torus", "elbow"):
            phi = sdf3d(name, shape, device=device, dtype=FP)
            fluid = phi > 0
            h = 1 / shape[1]
            for contrast in (1, 100):
                a = torch.ones_like(phi)
                if contrast == 100:
                    # A low-permeability sleeve along the curved fluid interface.
                    a[phi < 2 * h] = 0.01
                row = dict(shape=shape, geometry=name, contrast=contrast, repeats=repeats)
                for method in ("jacobi", "multigrid"):
                    s = MaskedEllipticSCF3D(
                        fluid,
                        h,
                        preconditioner=method,
                        check_interval=4,
                        max_iter=4096,
                        tol=1.0e-12,
                    )
                    velocity = [phi.new_zeros(f.shape) for f in s.faces]
                    velocity[0].fill_(1)
                    t = now(device)
                    plan = s.prepare(a)
                    prep = now(device) - t
                    # Warm kernels without reusing pressure or Krylov state.
                    s.project(*velocity, plan=plan)
                    t = now(device)
                    for _ in range(repeats):
                        if method == "jacobi":
                            result = s.project(*velocity, alpha=a)
                        else:
                            result = s.project(*velocity, plan=plan)
                    ms = (now(device) - t) * 1000 / repeats
                    div = float(s.divergence(*result[:3]).abs().amax())
                    row[method] = dict(
                        ms=ms,
                        prepare_ms=1000 * prep,
                        iterations=s.last_iterations,
                        levels=plan.level_shapes,
                        divergence=div,
                        passed=div < 1.0e-11,
                    )
                    del s, plan
                row["speedup"] = row["jacobi"]["ms"] / row["multigrid"]["ms"]
                print("SCF", row)
                rows.append(row)
                save()


def tomography(report, device, smoke):
    n = 16 if smoke else 32
    shape = (n,) * 3
    fine = (2 * n,) * 3
    started = now(device)
    phi = sdf3d("sphere", fine, device=device, dtype=FP)
    dns = Obstacle3DDNS(phi, inlet=1.0, nu=NU)
    state = dns.initial()
    steps = 2 if smoke else 10
    for _ in range(steps):
        state = dns.step(state, 0.002)
    truth = F.avg_pool3d(cell_velocity(*state)[None], 2)[0]
    mask = F.avg_pool3d((phi <= 0).double()[None, None], 2)[0, 0] >= 0.5
    # One location per jittered 2x2x2 stratum, then sample half of the
    # strata. Keep fluid-only probes. No solid signal is supplied.
    rng = torch.Generator().manual_seed(992)
    probes = torch.cartesian_prod(*[torch.arange(0, n, 2)] * 3)
    probes += torch.randint(2, probes.shape, generator=rng)
    probes = probes[torch.randperm(len(probes), generator=rng)[: n**3 // 16]].to(device)
    probes = probes[~mask[tuple(probes.T)]]
    ids = (probes[:, 0] * n + probes[:, 1]) * n + probes[:, 2]
    sigma = 0.003
    data = truth.flatten(1)[:, ids].T + sigma * torch.randn(
        probes.shape, dtype=FP, generator=rng
    ).to(device)
    acquired = now(device)
    iters = 3 if smoke else 100
    fit = invert_freeform_3d_obstacle(shape, probes, data, true_mask=mask, iterations=iters)
    end = now(device)
    # Random voxel subset at a heterogeneous trial, independent of the true shape.
    solver = MaskedEllipticSCF3D(torch.ones_like(mask), 1 / n)
    trial = (0.5 * torch.randn(shape, dtype=FP, generator=rng) - 2).to(device).requires_grad_()

    def loss(x):
        return _objective(solver, x, ids, data, 1.0, 0.01, 0.025)[0]

    subset = torch.randperm(n**3, generator=rng)[: 4 if smoke else 16].tolist()
    adj = torch.autograd.grad(loss(trial), trial)[0].flatten()[subset]
    eps = 1.0e-4
    with torch.no_grad():
        fd = []
        for i in subset:
            perturb = torch.zeros_like(trial)
            perturb.view(-1)[i] = eps
            fd.append((loss(trial + perturb) - loss(trial - perturb)) / (2 * eps))
        fd = torch.stack(fd)
    rel = float((fd - adj).norm() / fd.norm())
    iou = fit.iou_history[-1]
    wake = (fit.velocity - truth)[:, 5 * n // 8 :]
    row = report["tomography"] = dict(
        fine=fine,
        shape=shape,
        unknowns=n**3,
        truth="sphere",
        nu=NU,
        dt=0.002,
        steps=steps,
        noise_std=sigma,
        seed=992,
        probe_count=len(ids),
        iterations=iters,
        acquisition_s=acquired - started,
        fit_s=end - acquired,
        gradient_s=now(device) - end,
        iou=iou,
        dice=2 * iou / (1 + iou),
        wake_rmse=float(wake.square().mean().sqrt()),
        iou_history=fit.iou_history,
        loss=fit.loss_history,
        objective=fit.objective_history,
        fd=dict(
            indices=subset,
            epsilon=eps,
            implicit=adj.tolist(),
            central=fd.tolist(),
            relative_error=rel,
            passed=rel < 1.0e-6,
        ),
        probes=probes.tolist(),
        reference=mask.int().tolist(),
        occupancy=array(fit.logits.sigmoid()),
    )
    print("Tomography", {k: v for k, v in row.items() if isinstance(v, (float, int))}, "FD", rel)


def curl(x, h):
    (_, uy, uz), (vx, _, vz), (wx, wy, _) = [torch.gradient(f, spacing=h) for f in x]
    return torch.stack((wy - vz, uz - wx, vx - uy))


def training_set(device, cfg):
    """No OOD builder calls in trajectory generation, initialization or fitting."""
    samples = []
    for seed in cfg["seeds"]:
        phi = sdf3d("train", cfg["shape"], device=device, dtype=FP, seed=seed)
        inlet = 0.96 + 0.02 * (seed % 5)
        nu = NU * (0.85 + 0.1 * (seed % 4))
        dns = Obstacle3DDNS(phi, inlet=inlet, nu=nu)
        state = dns.initial()
        states = [state]
        for _ in range(cfg["length"]):
            for _ in range(cfg["stride"]):
                state = dns.step(state, cfg["dt"] / cfg["stride"])
            states.append(state)
        samples.append((phi, inlet, nu, states))
        print("Generated training trajectory", seed, inlet, nu)
    return samples


def fit(model, samples, cfg, device, arm, smoke):
    start = now(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    updates = len(cfg["horizons"]) * len(samples) * cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=0.0002)
    contexts = [model.prepare(phi, inlet=u, nu=nu) for phi, u, nu, _ in samples]
    losses = []
    for horizon in cfg["horizons"]:
        for epoch in range(cfg["epochs"]):
            for k, (ctx, (phi, _, _, states)) in enumerate(zip(contexts, samples)):
                i = (epoch * 7 + k * 3 + horizon) % (len(states) - horizon)
                optimizer.zero_grad(set_to_none=True)
                z = model.encode(states[i], ctx)
                z = model.rollout_latent(z, cfg["dt"], horizon, ctx)
                pred = cell_velocity(*model.decode(z, ctx))
                target = cell_velocity(*states[i + horizon])
                coarse = cell_velocity(*model.latent_velocity(z, ctx))
                gt = F.avg_pool3d(target[None], 4)[0]
                # Emphasize wall layers, vorticity and the near wake in both arms.
                weights = 1 + 4 * torch.exp(-10 * phi.abs())
                err = pred - target
                vort = curl(err, 1.0)
                loss = ((err.square() + 0.2 * vort.square()) * weights).mean()
                loss = loss + 0.2 * (coarse - gt).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach()))
        print(arm, "horizon", horizon, "updates", len(losses), "loss", losses[-1])
    seconds = now(device) - start
    model.eval()
    if not smoke:
        torch.save(model.state_dict(), f"checkpoints/v090_{arm}.pt")
    return dict(
        parameters=sum(p.numel() for p in model.parameters()),
        losses=losses,
        updates=len(losses),
        seconds=seconds,
    )


def field_metrics(state, target, phi, solver):
    """Full cell speeds and blocked normal MAC fluxes are distinct quantities."""
    x = cell_velocity(*state)
    h = 1 / phi.size(1)
    solid = phi <= 0
    wake = torch.zeros_like(solid)
    last = int(torch.where(solid.any((1, 2)))[0][-1])
    wake[
        last + 1 :, phi.size(1) // 6 : 5 * phi.size(1) // 6, phi.size(2) // 6 : 5 * phi.size(2) // 6
    ] = True
    err = (x - target)[:, wake]
    omega = curl(x, h)
    speed = x.norm(dim=0)
    e = float(0.5 * x[:, ~solid].square().sum(0).mean())
    e0 = float(0.5 * target[:, ~solid].square().sum(0).mean())
    blocked = max(float((q * (~m)).abs().max()) for q, m in zip(state, solver.faces))
    # Use the same two central planes for all arms.
    iy, iz = (phi.size(d) // 2 for d in (1, 2))
    return dict(
        wake_start=last + 1,
        wake_nrmse=float(err.norm() / target[:, wake].norm()),
        wake_vorticity_rmse=float((omega - curl(target, h))[:, wake].square().mean().sqrt()),
        kinetic_energy=e,
        energy_relative_error=abs(e / e0 - 1),
        solid_peak_speed=float(speed[solid].max()),
        blocked_face_peak=blocked,
        divergence=float(solver.divergence(*state).abs().max()),
        centerline_u=array(x[0, :, iy, iz]),
        xy_speed=array(speed[:, :, iz]),
        xz_vorticity=array(omega[1, :, iy, :]),
    )


def latent_diagnostics(model, z, context, steps, dt):
    peak = []
    for j in range(steps + 1):
        if j:
            z = model.step_latent(z, dt, context)
        vel = model.latent_velocity(z, context)
        div = context.solver.divergence(*vel).abs().max()
        speed = cell_velocity(*vel).norm(dim=0)
        penetration = (speed * (~context.solver.fluid)).amax()
        flux = torch.stack(
            [(q * (~m)).abs().max() for q, m in zip(vel, context.solver.faces)]
        ).max()
        peak.append(torch.stack([div, penetration, flux]))
    history = torch.stack(peak)
    return dict(
        zip(("peak_divergence", "solid_peak_speed", "blocked_face_peak"), history.amax(0).tolist())
    ), z


@torch.no_grad()
def evaluate(name, models, device, cfg):
    shape, dt, steps, stride = (cfg[k] for k in ("shape", "dt", "steps", "stride"))
    phi = sdf3d(name, shape, device=device, dtype=FP)
    dns = Obstacle3DDNS(phi, inlet=1.0, nu=NU)
    state = dns.initial()
    for _ in range(cfg["spinup"]):
        state = dns.step(state, dt / stride)
    initial = state
    t = now(device)
    for _ in range(steps * stride):
        state = dns.step(state, dt / stride)
    seconds = now(device) - t
    target = cell_velocity(*state)
    ref = field_metrics(state, target, phi, dns.solver)
    ref.update(seconds=seconds)
    print(name, "DNS", seconds, ref["divergence"])
    row = dict(
        dns=ref,
        xy_solid=(phi[:, :, shape[2] // 2] <= 0).int().tolist(),
        xz_solid=(phi[:, shape[1] // 2, :] <= 0).int().tolist(),
    )
    if name == "sphere":
        re = 2 * SPHERE_RADIUS / NU
        if not 20 < re < 260:
            raise ValueError("Clift–Grace–Weber branch outside validity interval")
        cd = 24 / re * (1 + 0.1935 * re**0.6305)
        observed = float(dns.drag_coefficient())
        row["drag"] = dict(
            reynolds=re, clift_grace_weber=cd, dns=observed, relative_error=abs(observed / cd - 1)
        )
        print("Sphere", row["drag"])
        # Reconstruct pressure identically for all three velocity fields using
        # a fresh Euler probe. This is a separate, untimed traction diagnostic.
        dns.step(tuple(q.clone() for q in state), dt / stride)
        row["drag"]["dns_euler"] = float(dns.drag_coefficient())
    if name == "torus":
        center = round(0.35 * shape[0])
        r = (torch.arange(shape[1], device=device) + 0.5) / shape[1] - 0.5
        bore = r[:, None].square() + r.square() < (0.20 - 0.085) ** 2
        row["bore_flux"] = dict(dns=float(state[0][center][bore].sum() / shape[1] ** 2))
    for arm, model in models.items():
        t = now(device)
        ctx = model.prepare(phi, inlet=1.0, nu=NU)
        prep = now(device) - t
        # Warm each operator, including graph capture, outside inference timing.
        warm = model.encode(initial, ctx)
        model.decode(model.step_latent(warm, dt, ctx), ctx)
        t0 = now(device)
        z = model.encode(initial, ctx)
        t1 = now(device)
        final = model.rollout_latent(z, dt, steps, ctx)
        t2 = now(device)
        prediction = model.decode(final, ctx)
        t3 = now(device)
        metrics = field_metrics(prediction, target, phi, dns.solver)
        if name == "sphere":
            dns.step(prediction, dt / stride)
            row["drag"][arm + "_euler"] = float(dns.drag_coefficient())
        if name == "torus":
            row["bore_flux"][arm] = float(prediction[0][center][bore].sum() / shape[1] ** 2)
        latent, replay = latent_diagnostics(model, z, ctx, steps, dt)
        residual = float((final - replay).abs().max())
        timing = dict(
            prepare_s=prep,
            encode_s=t1 - t0,
            rollout_s=t2 - t1,
            decode_s=t3 - t2,
            total_s=t3 - t0,
            speedup=seconds / (t3 - t0),
        )
        row[arm] = dict(
            timing=timing,
            latent=latent,
            decoded=metrics,
            replay_max_diff=residual,
            latent_shape=list(z.shape),
            decodes=1,
            divergence_pass=max(metrics["divergence"], latent["peak_divergence"]) < 1e-11,
            speed_pass=timing["speedup"] >= 20,
        )
        print(name, arm, timing, latent, "NRMSE", metrics["wake_nrmse"])
        del ctx
    return row


def rollout(report, device, smoke, save):
    train = dict(
        shape=(16, 16, 16) if smoke else (64, 48, 48),
        seeds=list(range(2 if smoke else 8)),
        stride=1 if smoke else 6,
        dt=2 * DT,
        length=3 if smoke else 16,
        horizons=[1, 2] if smoke else [1, 3, 6, 10],
        epochs=1 if smoke else 3,
    )
    test = dict(
        shape=(16, 16, 16) if smoke else SHAPE,
        steps=3 if smoke else 40,
        dt=DT,
        stride=1 if smoke else 6,
        spinup=2 if smoke else 60,
        inlet=1.0,
        nu=NU,
    )
    report.update(training=dict(config=train), ood={}, forecast=test)
    t = now(device)
    samples = training_set(device, train)
    report["training"]["generation_s"] = now(device) - t
    models = dict(
        pxd=PxD3DGeomLatentWorldModel().to(device),
        baseline=Unconstrained3DGeomBaseline().to(device),
    )
    models["baseline"].load_state_dict(models["pxd"].state_dict())
    for arm, model in models.items():
        report["training"][arm] = fit(model, samples, train, device, arm, smoke)
        save()
    del samples
    for name in NAMES:
        report["ood"][name] = evaluate(name, models, device, test)
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="small, local CPU plumbing check")
    smoke = parser.parse_args().smoke
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
    if not smoke and (
        not job or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA L40"
    ):
        sys.exit("Require one L40 via jsub or --smoke")
    device = torch.device("cpu" if smoke else "cuda:0")
    torch.set_num_threads(1 if smoke else 8)
    torch.manual_seed(909)
    mode = "smoke" if smoke else "gpu"
    path = Path(f"benchmarks/v090_{mode}_benchmark.json")
    files = [
        Path(f"benchmarks/{name}")
        for name in ("run_gpu_v090.sh", "run_v090_gpu_bench.py", "run_v030_gpu_bench.py")
    ]
    files.extend(sorted(Path("src/pxd_fluid_world/turb3d").glob("*.py")))
    env = dict(
        device="cpu" if smoke else torch.cuda.get_device_name(0),
        job=job,
        node=socket.gethostname(),
        executable=sys.executable,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        started=datetime.now(timezone.utc).isoformat(),
        seed=909,
    )
    print(env)

    def digest(p):
        return sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    report = dict(
        version=__version__,
        mode=mode,
        environment=env,
        state_dtype="float64",
        neural_dtype="float32",
        source_sha256={str(p): digest(p) for p in files},
    )
    if not smoke:
        watch = GPUWatch()
        watch.sample()
        if watch.other_pids:
            sys.exit(f"GPU occupied {watch.status()}")
        worker = threading.Thread(target=watch.monitor, daemon=True)
        worker.start()
        Path("checkpoints").mkdir(exist_ok=True)
    start = now(device)

    def save():
        report.update(elapsed_s=now(device) - start)
        if not smoke:
            watch.sample()
            report.update(
                gpu_watch=watch.status(), peak_allocated_bytes=torch.cuda.max_memory_allocated()
            )
            print("Checkpoint", round(report["elapsed_s"], 1), watch.status())
            if watch.other_pids or watch.failures:
                sys.exit(f"Exclusivity failure {watch.status()}")
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8"
        )
        tmp.replace(path)

    try:
        report["gradient"] = gradient_audit(device, 16 if smoke else 32)
        print("Sternheimer", report["gradient"])
        save()
        scaling(report, device, smoke, save)
        tomography(report, device, smoke)
        save()
        rollout(report, device, smoke, save)
    finally:
        if not smoke:
            watch.stop.set()
            worker.join()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
