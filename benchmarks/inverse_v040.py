"""Sharp RK2 observations, free-form tomography and joint wake assimilation."""

from dataclasses import asdict, replace
from hashlib import sha256

import torch
from torch.nn.functional import pad

from pxd_fluid_world import (
    MaskedMACGrid,
    PhysicalProbeSpec,
    condition_vector,
    mac_to_collocated,
    make_tube_domain,
    sample_sharp_nontwin_observations,
)
from pxd_fluid_world.inverse_sensors import (
    LongHorizon4DVarConfig,
    invert_long_horizon_vortex_4dvar,
    restrict_mac,
)

SEED = 2026
SITES = PhysicalProbeSpec(
    tuple(
        (x, y)
        for x in (0.214, 0.410, 0.449, 0.652)
        for y in (0.267, 0.464, 0.513, 0.575, 0.633, 0.724)
    )
)
FAR = PhysicalProbeSpec(
    tuple((x, y) for x in (0.556, 0.625, 0.735, 0.884) for y in (0.349, 0.423, 0.511, 0.593))
)


def centers(n):
    coord = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    return coord[:, None], coord


def shapes(n):
    x, y = centers(n)
    ell = (x >= 0.25) & (x < 0.604) & (y >= 0.316) & (y < 0.688)
    return {
        "L": ell & ((x < 0.368) | (y < 0.433)),
        "twins": ((x - 0.296).square() + (y - 0.401).square() < 0.079**2)
        | ((x - 0.546).square() + (y - 0.592).square() < 0.078**2),
    }


def digest(mask):
    return sha256(mask.cpu().numpy().tobytes()).hexdigest()


def generate(mask, speed, mu, device, steps, dt, ratio, probes, sigma, seed=SEED):
    n = mask.shape[0]
    grid = MaskedMACGrid(n, n, name="tube", fluid_mask=~mask).to(device)
    cond = condition_vector(*torch.tensor([speed, 1, mu], dtype=torch.double), grid)
    return sample_sharp_nontwin_observations(
        grid,
        cond,
        steps * ratio,
        dt / ratio,
        ratio,
        probes,
        sigma,
        seed,
        reference_factor=ratio,
        advection_scheme="legacy",
    )


def curl(cells):
    u, v = cells.unbind(-3)
    h = 1 / u.shape[-1]
    return torch.gradient(v, spacing=h, dim=-2)[0] - torch.gradient(u, spacing=h, dim=-1)[0]


def arrays(t):
    return t.detach().cpu().numpy().round(7).tolist()


def case_record(name, speed, mu, truth, snapshots):
    return dict(
        name=name,
        u_in=speed,
        mu=mu,
        truth=dict(
            mask=truth.fine_mask.int().tolist(),
            mask_sha256=digest(truth.fine_mask),
            curl=arrays(curl(mac_to_collocated(truth.velocity))[[s - 1 for s in snapshots]]),
        ),
        fits=[],
    )


def chamfer(a, b):
    """Symmetric mean nearest Euclidean distance between four-neighbor outlines."""

    def boundary(m):
        p = pad(m, (1, 1, 1, 1))
        core = p[2:, 1:-1] & p[:-2, 1:-1] & p[1:-1, 2:] & p[1:-1, :-2]
        return torch.nonzero(m & ~core).double()

    x, y = boundary(a), boundary(b)
    if not len(x) or not len(y):
        return None
    d = torch.cdist(x, y)
    return (0.5 * (d.amin(1).mean() + d.amin(0).mean())).item()


def score(result, truth, snapshots, case, cfg, sigma, method):
    """All methods scored on the same coarse support, across *all* sampled times."""
    n = truth.mask.shape[0]
    factor = result.alpha.shape[-1] // n
    mask = result.mask.reshape(n, factor, n, factor).double().mean((1, 3)) >= 0.5
    iou = (mask & truth.mask).sum().item() / (mask | truth.mask).sum().item()
    cells = mac_to_collocated(restrict_mac(result.velocity, factor))
    ref = mac_to_collocated(truth.velocity)
    omega = curl(cells)
    start = int(0.55 * n + 0.5)

    def rms(t):
        return t[..., start:, :].square().mean().sqrt().item()

    row = dict(
        method=method,
        parameterization="disk" if cfg.initial_geometry else "pixels",
        sigma=sigma,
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
        loss_history=result.loss_history,
        horizon_history=result.horizon_history,
        config=asdict(cfg),
        alpha=arrays(result.alpha),
        curl=arrays(omega[[s - 1 for s in snapshots]]),
    )
    case["fits"].append(row)
    print(
        case["name"],
        method,
        row["parameterization"],
        sigma,
        f"IoU={iou:.4f} wake={row['wake_velocity_rmse']:.5g} {result.seconds:.2f}s",
        flush=True,
    )
    return row


def settings(n, steps, dt, ratio, probes, snapshots):
    return dict(
        resolution=n,
        truth_resolution=ratio * n,
        steps=steps,
        dt=dt,
        fine_dt=dt / ratio,
        sample_every=ratio,
        probes=probes.locations,
        snapshots=snapshots,
        cases=[],
        seed=SEED,
        channels=["u", "v"],
        metrics="Common coarse support. Velocity and curl RMSE over all frames, x >= 0.55. "
        "Mask by >=50% solid coverage. Symmetric boundary Chamfer in coarse cells.",
    )


def run_tomography(device, fast=False):
    n, steps = (16, 2) if fast else (64, 4)
    grid = make_tube_domain(n, n, lx=1).to(device)
    dt = 0.15 / n
    spec = settings(n, steps, dt, 4, SITES, [steps])
    spec["num_params"] = n**2
    cfg = LongHorizon4DVarConfig(
        dt=dt,
        horizon_schedule=(steps,),
        iterations=(3 if fast else 100,),
        checkpoint_steps=0,
        optimize_conditions=False,
        initial_u_in=1.0,
        initial_mu=0.0013,
        alpha_min=0.01,
        lr=1.0,
        tv_weight=0.08,
        sparse_weight=0.007,
        binary_weight=0.14,
    )
    for name, mask in shapes(4 * n).items():
        truth = generate(mask, 1.0, cfg.initial_mu, device, steps, dt, 4, SITES, 0)
        case = case_record(name, 1.0, cfg.initial_mu, truth, [steps])
        # Paired noise across sigma, one independent draw per time, site and component.
        noise = torch.randn(
            truth.observations.shape,
            dtype=torch.double,
            generator=torch.Generator().manual_seed(SEED),
        ).to(device)
        for sigma in (0.001, 0.005, 0.01):
            data = truth.observations + sigma * noise
            result = invert_long_horizon_vortex_4dvar(grid, SITES, data, config=cfg)
            score(result, truth, [steps], case, cfg, sigma, "freeform")
        spec["cases"].append(case)
    return spec


def run_vortex(device, fast=False):
    n, windows = (16, (1, 2, 3)) if fast else (64, (10, 25, 50))
    steps = windows[-1]
    dt, speed, mu, sigma = 0.30 / n, 1.05, 0.0011, 0.002
    grid = make_tube_domain(n, n, lx=1).to(device)
    x, y = centers(n * 2)
    disk = (x - 0.32).square() + (y - 0.46).square() < 0.087**2
    truth = generate(disk, speed, mu, device, steps, dt, 2, FAR, sigma)
    spec = settings(n, steps, dt, 2, FAR, windows)
    spec["diameter_re"] = 0.174 * speed / mu
    case = case_record("disk", speed, mu, truth, windows)
    case["geometry"] = [0.32, 0.46, 0.087]
    spec["cases"].append(case)
    initial = (0.27, 0.51, 0.072)
    base = LongHorizon4DVarConfig(
        dt=dt,
        horizon_schedule=windows,
        iterations=(1, 1, 1) if fast else (8, 8, 8),
        checkpoint_steps=2 if fast else 10,
        initial_u_in=0.92,
        initial_mu=0.0016,
        alpha_min=0.01,
        tv_weight=0.002,
        sparse_weight=0.0004,
        binary_weight=0.004,
        gradient_smoothing=1.6,
        condition_lr=0.025,
        lr=0.65,
    )
    for parametric in (True, False):
        cfg = (
            replace(base, initial_geometry=initial)
            if parametric
            else replace(base, initial_blob=initial, upstream_limit=0.50)
        )
        for method in ("single", "progressive"):
            trial = (
                replace(cfg, horizon_schedule=(steps,), iterations=(sum(cfg.iterations),))
                if method == "single"
                else cfg
            )
            result = invert_long_horizon_vortex_4dvar(grid, FAR, truth.observations, config=trial)
            score(result, truth, windows, case, trial, sigma, method)
    return spec
