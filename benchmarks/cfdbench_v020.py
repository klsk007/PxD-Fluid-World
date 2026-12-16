"""Paired CFDBench training, closed-loop evaluation and a timed fine-grid reference."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from statistics import fmean
from time import perf_counter

import torch
import numpy as np
from solver_v020 import synchronize
from splits_v020 import case_paths
from torch.nn import functional as F

from pxd_fluid_world import (
    CFDBenchCase,
    FNO2dFluidBaseline,
    MaskedMACGrid,
    NS2DConfig,
    NS2DOracle,
    PxDFluidWorldModelV2,
    SyntheticCFDBenchDataset,
    UnconstrainedFluidBaselineV2,
    collocated_to_mac,
    mac_to_collocated,
)

MODELS = {
    "pxd": PxDFluidWorldModelV2,
    "unconstrained": UnconstrainedFluidBaselineV2,
    "fno": FNO2dFluidBaseline,
}


@dataclass
class Case:
    name: str
    split: str
    grid: MaskedMACGrid
    cells: torch.Tensor
    cond: torch.Tensor
    dt: float

    def info(self):
        return dict(
            case=self.name,
            split=self.split,
            frames=len(self.cells),
            conditions=self.cond.tolist(),
            dt=self.dt,
        )


def load_cases(root, device, fast):
    """Use native frames starting at zero, with no interpolation or padding."""
    if fast:
        synthetic = SyntheticCFDBenchDataset(
            4, problems=("tube", "cavity"), nx=12, ny=12, steps=3, dtype=torch.float64
        )
        paths = [("train", "tube"), ("train", "cavity"), ("id", "tube"), ("ood_geo", "cavity")]
    else:
        paths = list(case_paths())
    for idx, (split, name) in enumerate(paths):
        if fast:
            u, v, cond, mask, meta = synthetic[idx]
            name = f"synthetic/{name}/{idx}"
        else:
            case = CFDBenchCase(root / name)
            length = 81 if split == "train" else 41
            available = len(np.load(case.path / "u.npy", mmap_mode="r"))
            u, v, cond, mask, meta = case.load(dtype=torch.float64, frames=min(available, length))
            if not meta["valid_conditions"] or meta["rotated"] or mask.shape != (64, 64):
                raise ValueError(f"Incompatible case {name}")
            if split != "train" and len(u) != length:
                raise ValueError(f"Short test case {name}")
        grid = MaskedMACGrid(
            *mask.shape,
            *cond[-2:].tolist(),
            fluid_mask=mask,
            name=meta["problem"],
            u_bc=cond[0].item(),
        ).to(device)
        cells = torch.stack((u, v), 1).to(device)
        if not cells.isfinite().all():
            raise ValueError(f"Nonfinite data in {name}")
        yield Case(name, split, grid, cells, cond.to(device), meta["dt"])


def train(model, cases, fast):
    # Replay identical case order and temporal windows for each architecture.
    rng = Random(2026)
    epochs, batch, unroll = (1, 2, 1) if fast else (10, 8, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * len(cases))
    losses = []
    device = cases[0].grid.device
    synchronize(device)
    start = perf_counter()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for case in rng.sample(cases, len(cases)):
            ts = rng.choices(range(len(case.cells) - unroll), k=batch)
            ts = torch.tensor(ts, device=device)
            target = case.cells[ts[:, None] + torch.arange(1, unroll + 1, device=device)]
            initial = collocated_to_mac(case.cells[ts])
            optimizer.zero_grad(set_to_none=True)
            states = model.rollout(initial, case.cond, case.grid, unroll, case.dt)
            error = mac_to_collocated(states) - target
            # Equal case weight across very different velocity scales.
            loss = error.square().mean() / target.square().mean().clamp_min(1e-12)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            epoch_loss += loss.item()
        losses.append(epoch_loss / len(cases))
        print(type(model).__name__, epoch + 1, losses[-1], flush=True)
    synchronize(device)
    return dict(
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=perf_counter() - start,
        updates=epochs * len(cases),
        batch_size=batch,
        unroll=unroll,
        epoch_loss=losses,
    )


def spectrum(cells):
    """Radial kinetic energy in integer Fourier mode shells, including DC."""
    n, m = cells.shape[-2:]
    x, y = torch.fft.fftfreq(n, 1 / n), torch.fft.fftfreq(m, 1 / m)
    k = torch.hypot(x[:, None], y).round().long().flatten()
    weights = 0.5 * torch.fft.fft2(cells, norm="forward").abs().square().sum(-3)
    return torch.bincount(k, weights.flatten().cpu())


def fine_reference(case, fast):
    """Measure one CFL-limited RK2 step. Its physical interval differs from a snapshot."""
    n = 16 if fast else 128
    device, g = case.grid.device, case.grid
    fine = MaskedMACGrid(n, n, g.lx, g.ly, name=g.name, u_bc=g.u_bc).to(device)
    oracle = NS2DOracle(NS2DConfig(preconditioner="multigrid", advection_scheme="legacy"))
    cells = F.interpolate(case.cells[:1], (n, n), mode="bilinear", align_corners=False)[0]
    speed, rho, mu = case.cond[:3].tolist()
    dt = 0.2 / (
        max(abs(speed), cells.abs().max().item()) * (1 / fine.dx + 1 / fine.dy)
        + 2 * mu / rho * (fine.dx**-2 + fine.dy**-2)
    )
    state = oracle.step(collocated_to_mac(cells), case.cond, fine, dt)
    repeats = 1 if fast else 3
    synchronize(device)
    start = perf_counter()
    for _ in range(repeats):
        state = oracle.step(state, case.cond, fine, dt)
    synchronize(device)
    return dict(n=n, dt=dt, steps=repeats, ms=1000 * (perf_counter() - start) / repeats)


@torch.no_grad()
def evaluate(case, models, fast, example):
    g, device, target = case.grid, case.grid.device, case.cells[1:]
    initial = collocated_to_mac(case.cells[0])
    ref = fine_reference(case, fast)
    energy = spectrum(target[-1])
    row = dict(**case.info(), fine_ns=ref, models={})
    if g.name == "tube":
        row["reference_mean_u_over_inlet"] = (target[:, 0].mean((-2, -1)) / g.u_bc).tolist()
    else:
        row["reference_mean_lid_row_u"] = target[:, 0, :, -1].mean(-1).tolist()
    if (not fast and case.name == "cavity/geo/case0010") or (fast and case.split == "ood_geo"):
        example.update(
            case=case.name,
            lx=g.lx,
            ly=g.ly,
            fields={"reference": target[-1].tolist()},
            spectra={"reference": energy.tolist()},
            curves={},
        )
    for name, model in models.items():
        model(initial, case.cond, g, case.dt)  # exclude first-call setup
        synchronize(device)
        start = perf_counter()
        states = model.rollout(initial, case.cond, g, len(target), case.dt)
        synchronize(device)
        ms = 1000 * (perf_counter() - start) / len(target)
        pred = mac_to_collocated(states)
        rmse = (pred - target).square().mean((1, 2, 3)).sqrt()
        nrmse = rmse / target.square().mean((1, 2, 3)).sqrt().clamp_min(1e-12)
        div = g.divergence(states).abs().amax((-2, -1))
        walls = g.solid[0], g.solid[1] | g.dirichlet[1]
        wall = max((f * mask).abs().max().item() for f, mask in zip(states, walls))
        power = spectrum(pred[-1])
        row["models"][name] = dict(
            rmse_1=rmse[0].item(),
            nrmse_1=nrmse[0].item(),
            rmse_final=rmse[-1].item(),
            nrmse_final=nrmse[-1].item(),
            divergence_max=div.max().item(),
            wall_normal_max=wall,
            spectrum_rel_l1=((power - energy).abs().sum() / energy.sum()).item(),
            ms_per_frame=ms,
            fine_step_ratio=ref["ms"] / ms,
            nrmse_curve=nrmse.tolist(),
        )
        if example.get("case") == case.name:
            example["fields"][name] = pred[-1].tolist()
            example["curves"][name] = dict(nrmse=nrmse.tolist(), divergence=div.tolist())
            example["spectra"][name] = power.tolist()
    print(case.name, [round(r["nrmse_final"], 5) for r in row["models"].values()], flush=True)
    return row


def summarize(rows):
    summary = {}
    for split in sorted({case["split"] for case in rows}):
        summary[split] = {}
        for name in MODELS:
            scores = [case["models"][name] for case in rows if case["split"] == split]
            summary[split][name] = {
                key: (max if key.endswith("_max") else fmean)(r[key] for r in scores)
                for key, value in scores[0].items()
                if isinstance(value, (float, int))
            }
    return summary


def run_cfdbench(root, device, fast):
    cases = list(load_cases(root, device, fast))
    training = [c for c in cases if c.split == "train"]
    models, budget, example = {}, {}, {}
    for name, cls in MODELS.items():
        torch.manual_seed(2026)
        model = cls(channels=8 if fast else 32, modes=2 if fast else 4).to(device)
        budget[name] = train(model, training, fast)
        models[name] = model.eval()
    rows = [evaluate(case, models, fast, example) for case in cases if case.split != "train"]
    return dict(
        source="synthetic smoke" if fast else "chen-yingfa/CFDBench, native 64x64, first frames",
        horizon=3 if fast else 40,
        seed=2026,
        precision="float32 network, float64 MAC and conditions",
        protocol="Adam cosine 1e-3, normalized velocity MSE, paired random windows, frame 0 to free rollout",
        reference="fine_step_ratio = synchronized fine RK2 ms / learned frame ms, different physical dt",
        train_cases=[c.info() for c in training],
        training=budget,
        cases=rows,
        summary=summarize(rows),
        example=example,
    )
