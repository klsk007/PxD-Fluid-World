"""Matched-resolution controls and independent-noise, sharp-wall inverse experiments."""

from dataclasses import asdict, replace
from statistics import mean, stdev

import torch

from comparison_v040 import holdouts
from inverse_v040 import (
    FAR,
    SEED,
    SITES,
    arrays,
    case_record,
    centers,
    chamfer,
    curl,
    digest,
    settings,
    shapes,
)
from pxd_fluid_world import (
    MaskedMACGrid,
    V5AssimilationConfig,
    condition_vector,
    invert_long_horizon_vortex_4dvar,
    mac_to_collocated,
    make_tube_domain,
    rollout_v5,
    sample_sharp_nontwin_observations,
)
from pxd_fluid_world.inverse_sensors import restrict_mac


def acquire(mask, speed, mu, device, spec, probes, sigma, seed, projection_only=False):
    n = len(mask)
    grid = MaskedMACGrid(n, n, name="tube", fluid_mask=~mask).to(device)
    cond = condition_vector(*torch.tensor([speed, 1, mu], dtype=torch.double), grid)
    stride = spec["sample_every"]
    return sample_sharp_nontwin_observations(
        grid,
        cond,
        stride * (1 if projection_only else spec["steps"]),
        spec["fine_dt"],
        stride,
        probes,
        sigma,
        seed,
        reference_factor=n // spec["resolution"],
        advection_scheme="muscl",
        projection_only=projection_only,
    )


def protocol(n, steps, dt, ratio, probes, snapshots):
    info = settings(n, steps, dt, ratio, probes, snapshots)
    info.update(
        truth_scheme="sharp MUSCL midpoint RK2",
        metrics="Common coarse support, x >= 0.625 over all frames for strict wake. "
        ">=50% solid coverage. Symmetric boundary Chamfer in coarse cells.",
    )
    return info


def fit(grid, probes, truth, case, cfg, sigma, seed, method, snapshots, model=None):
    result = invert_long_horizon_vortex_4dvar(
        grid, probes, truth.observations, config=cfg, model=model
    )
    n = len(truth.mask)
    f = cfg.pixel_factor
    mask = result.mask.reshape(n, f, n, f).double().mean((1, 3)) >= 0.5
    iou = ((mask & truth.mask).sum() / (mask | truth.mask).sum().double()).item()
    cells = mac_to_collocated(restrict_mac(result.velocity, f))
    ref = mac_to_collocated(truth.velocity)
    omega = curl(cells)

    def rms(delta):
        return delta[..., 5 * n // 8 :, :].square().mean().sqrt().item()

    row = dict(
        method=method,
        sigma=sigma,
        noise_seed=seed,
        observation_sha256=digest(truth.observations),
        iou=iou,
        dice=2 * iou / (1 + iou),
        chamfer=chamfer(mask, truth.mask),
        wake_velocity_rmse=rms(cells - ref),
        wake_vorticity_rmse=rms(omega - curl(ref)),
        u_in=result.u_in,
        mu=result.mu,
        geometry=result.geometry,
        u_error_pct=100 * abs(result.u_in / case["u_in"] - 1),
        mu_error_pct=100 * abs(result.mu / case["mu"] - 1),
        peak_divergence=result.peak_divergence,
        seconds=result.seconds,
        horizon_history=result.horizon_history,
        loss_history=result.loss_history,
        config=asdict(cfg),
        alpha=arrays(result.alpha),
        curl=arrays(omega[[i - 1 for i in snapshots]]),
    )
    case["fits"].append(row)
    print(
        case["name"],
        method,
        sigma,
        seed,
        f"IoU {iou:.4f} U {result.u_in:.4f} mu {result.mu:.6g} {result.seconds:.2f}s",
        flush=True,
    )
    return row


@torch.no_grad()
def viscosity_pair(grid, mask, speed, mu, cfg, model):
    """Evaluate all trainable engines at common true operating and occupancy inputs."""
    n = grid.nx // cfg.pixel_factor
    a = mask.to(grid.device).double().reshape(n, 2, n, 2).mean((1, 3))
    if cfg.fixed_init:
        a = torch.full_like(a, -cfg.initial_logit).sigmoid()
        speed, mu = cfg.initial_u_in, cfg.initial_mu
    a = 1 - (1 - cfg.alpha_min) * a
    f = cfg.pixel_factor
    alpha = a.repeat_interleave(f, 0).repeat_interleave(f, 1).expand(2, -1, -1)
    cond = condition_vector(speed, 1.0, mu * a.new_tensor([0.01, -0.01]).exp(), grid)
    full = rollout_v5(grid, alpha, cond, cfg.horizon_schedule[-1], cfg, model)
    return mac_to_collocated(
        restrict_mac(tuple(t[:, cfg.substeps - 1 :: cfg.substeps] for t in full), f)
    )


def aggregate(rows):
    fields = [
        "iou",
        "dice",
        "chamfer",
        "u_error_pct",
        "mu_error_pct",
        "wake_velocity_rmse",
        "wake_vorticity_rmse",
        "seconds",
    ]
    if "mu_cosine" in rows[0]:
        fields += ["mu_cosine", "mu_norm_ratio"]
    return {
        field: dict(mean=mean(values), std=stdev(values))
        for field in fields
        if None not in (values := [r[field] for r in rows])
    }


def run_matrix(device, fast=False):
    from training_v050 import sharp_tangent_pair, train_models, viscosity_score

    n, steps = (16, 2) if fast else (64, 4)
    dt, sigma = 0.17 / n, 0.002
    spec = protocol(n, steps, dt, 2, SITES, [steps])
    grid = make_tube_domain(n, n, lx=1).to(device)
    fine = make_tube_domain(2 * n, 2 * n, lx=1).to(device)
    tests = holdouts(n * 2)
    models, training = train_models(grid, steps, dt, tests, fast)
    spec.update(training)
    engines = {"Fixed-Init": None, "Fine PDE": None, "Coarse PDE": None, **models}
    base = V5AssimilationConfig(
        dt=dt,
        horizon_schedule=(steps,),
        iterations=(2 if fast else 48,),
        checkpoint_steps=0,
        initial_u_in=1.0,
        initial_mu=0.0016,
        lr=1.0,
        tv_weight=0.06,
        sparse_weight=0.006,
        binary_weight=0.1,
        cuda_graphs=not fast,
    )
    for i, (name, (mask, speed, mu)) in enumerate(tests.items()):
        seed = SEED + i
        truth = acquire(mask, speed, mu, device, spec, SITES, sigma, seed)
        case = case_record(name, speed, mu, truth, [steps])
        ref = sharp_tangent_pair(mask, speed, mu, device, steps, dt)
        for key, model in engines.items():
            factor = 2 if key == "Fine PDE" else 1
            native = fine if factor == 2 else grid
            cfg = replace(
                base, substeps=factor, pixel_factor=factor, fixed_init=key == "Fixed-Init"
            )
            row = fit(native, SITES, truth, case, cfg, sigma, seed, key, [steps], model)
            pair = viscosity_pair(native, mask, speed, mu, cfg, model)
            row["mu_cosine"], row["mu_norm_ratio"] = viscosity_score(pair, ref)
        spec["cases"].append(case)
    spec["summary"] = {}
    for key in engines:
        rows = [r for c in spec["cases"] for r in c["fits"] if r["method"] == key]
        total = sum(r["seconds"] for r in rows)
        offline = spec["training"][key]["offline_seconds"] if key in models else 0
        spec["summary"][key] = dict(
            metrics=aggregate(rows),
            peak_divergence=max(r["peak_divergence"] for r in rows),
            total_seconds=total,
            offline_seconds=offline,
            amortized_seconds=(total + offline) / len(rows),
        )
    return spec


def run_wake(device, fast=False):
    n, windows = (16, (1, 2, 3)) if fast else (64, (10, 25, 50))
    dt, speed, mu, sigma = 0.30 / n, 1.05, 0.0011, 0.002
    spec = protocol(n, windows[-1], dt, 4, FAR, windows)
    # Halve the nominal fine step again for viscous stability at 256².
    spec.update(sample_every=8, fine_dt=dt / 8)
    grid = make_tube_domain(n, n, lx=1).to(device)
    x, y = centers(n * 4)
    mask = (x - 0.32).square() + (y - 0.46).square() < 0.087**2
    truth = acquire(mask, speed, mu, device, spec, FAR, sigma, SEED)
    case = case_record("disk", speed, mu, truth, windows)
    case["geometry"] = [0.32, 0.46, 0.087]
    spec["cases"].append(case)
    for scheme in ("upwind", "muscl"):
        cfg = V5AssimilationConfig(
            dt=dt,
            horizon_schedule=windows,
            iterations=(1, 1, 1) if fast else (8, 8, 8),
            checkpoint_steps=2 if fast else 10,
            initial_geometry=(0.27, 0.51, 0.072),
            initial_u_in=0.92,
            initial_mu=0.0016,
            advection_scheme=scheme,
            condition_interval=2,
            cuda_graphs=not fast,
        )
        fit(grid, FAR, truth, case, cfg, sigma, SEED, scheme, windows)
    return spec


def run_noise(device, fast=False):
    n, steps = (16, 2) if fast else (64, 4)
    dt = 0.15 / n
    grid = make_tube_domain(n, n, lx=1).to(device)
    spec = protocol(n, steps, dt, 4, SITES, [steps])
    base = V5AssimilationConfig(
        dt=dt,
        horizon_schedule=(steps,),
        iterations=(2 if fast else 64,),
        checkpoint_steps=0,
        optimize_conditions=False,
        initial_u_in=1.0,
        initial_mu=0.0013,
        lr=1.0,
        tv_weight=0.08,
        sparse_weight=0.007,
        binary_weight=0.14,
        cuda_graphs=not fast,
    )
    for j, (name, mask) in enumerate(shapes(4 * n).items()):
        clean = acquire(mask, 1.0, base.initial_mu, device, spec, SITES, 0.0, SEED)
        initial = acquire(mask, 1.0, base.initial_mu, device, spec, SITES, 0.0, SEED, True)
        case = case_record(name, 1.0, base.initial_mu, clean, [steps])
        case["initial_curl"] = arrays(curl(mac_to_collocated(initial.velocity))[0])
        case["summary"] = []
        for i, sigma in enumerate((0.001, 0.005, 0.01)):
            for method, data in (("dynamics", clean), ("projection", initial)):
                static = method == "projection"
                cfg = replace(
                    base, projection_only=static, horizon_schedule=(1 if static else steps,)
                )
                rows = []
                for k in range(3):
                    seed = SEED + 100 * (j + 1) + 3 * i + k
                    noise = torch.randn(
                        data.observations.shape,
                        dtype=torch.double,
                        generator=torch.Generator().manual_seed(seed),
                    ).to(device)
                    obs = replace(data, observations=data.observations + sigma * noise)
                    rows.append(
                        fit(
                            grid,
                            SITES,
                            obs,
                            case,
                            cfg,
                            sigma,
                            seed,
                            method,
                            [cfg.horizon_schedule[-1]],
                        )
                    )
                case["summary"].append(dict(method=method, sigma=sigma, metrics=aggregate(rows)))
        spec["cases"].append(case)
    return spec
