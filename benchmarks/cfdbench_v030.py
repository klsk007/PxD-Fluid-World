"""Paired, balanced training and free rollouts on native or packed CFDBench windows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import numpy as np
import torch
from cfdbench_v020 import spectrum
from solver_v020 import synchronize
from splits_v030 import case_paths, frame_count, frame_start

from pxd_fluid_world import (
    CFDBenchCase,
    MaskedMACGrid,
    SyntheticCFDBenchDataset,
    collocated_to_mac,
    estimate_cylinder_velocity,
    mac_to_collocated,
)
from pxd_fluid_world.world_model import (
    FNO2dFluidBaselineV3,
    PxDFluidWorldModelV3,
    UnconstrainedFluidBaselineV3,
)

PROBLEMS = ("cylinder", "dam", "tube", "cavity")
MODELS = dict(
    pxd=PxDFluidWorldModelV3, unconstrained=UnconstrainedFluidBaselineV3, fno=FNO2dFluidBaselineV3
)
CURRICULUM = ((1, 512), (4, 640), (8, 384))


@dataclass
class Case:
    name: str
    split: str
    grid: MaskedMACGrid
    cells: torch.Tensor
    cond: torch.Tensor
    dt: float
    start: int
    observations: torch.Tensor | None = None

    def observe(self, velocity):
        if self.observations is None:
            return velocity
        return torch.stack((torch.linalg.vector_norm(velocity, dim=-3), velocity.select(-3, 0)), -3)

    def info(self):
        return dict(
            case=self.name,
            problem=self.grid.name,
            split=self.split,
            start=self.start,
            frames=len(self.cells),
            conditions=self.cond.tolist(),
            dt=self.dt,
            solid_cells=int((~self.grid.fluid_mask).sum()),
        )


def load_cases(root: Path, device, fast):
    if fast:
        paths = [(split, problem) for split in ("train", "ood_geo") for problem in PROBLEMS]
        synthetic = SyntheticCFDBenchDataset(
            len(paths), problems=PROBLEMS, nx=12, ny=12, steps=3, dtype=torch.float64
        )
    else:
        paths = list(case_paths())
    for index, (split, name) in enumerate(paths):
        if fast:
            start = 0
            u, v, cond, mask, meta = synthetic[index]
            name = f"synthetic/{name}/{index}"
        else:
            case = CFDBenchCase(root / name)
            start, count = frame_start(name), frame_count(name)
            available = len(np.load(case.path / "u.npy", mmap_mode="r"))
            offset = 0 if available == count else start
            u, v, cond, mask, meta = case.load(dtype=torch.float64, frames=offset + count)
            u, v = u[offset:], v[offset:]
            if not meta["valid_conditions"] or meta["rotated"] or mask.shape != (64, 64):
                raise ValueError(f"Incompatible case {name}")
        grid = MaskedMACGrid(
            *mask.shape,
            *cond[-2:].tolist(),
            fluid_mask=mask,
            name=meta["problem"],
            u_bc=cond[0].item(),
        )
        cells = torch.stack((u, v), 1)
        observations = None
        if grid.name == "cylinder" and not fast:
            if (u + 1e-7 < v.abs()).any():
                raise ValueError(f"Unexpected speed / axial channels in {name}")
            observations = cells.to(device)
            cells = estimate_cylinder_velocity(u, v, grid)
        if not cells.isfinite().all():
            raise ValueError(f"Nonfinite velocity in {name}")
        yield Case(
            name,
            split,
            grid.to(device),
            cells.to(device),
            cond.to(device),
            meta["dt"],
            start,
            observations,
        )


def paired_batches(training, curriculum, batch_size):
    """Equal updates per problem, shuffled cases without replacement within a problem."""
    rng = Random(2026)
    groups = {p: [c for c in training if c.grid.name == p] for p in PROBLEMS}
    pools = {p: [] for p in groups}
    for horizon, updates in curriculum:
        for _ in range(updates // len(groups)):
            for p in rng.sample(PROBLEMS, len(groups)):
                if not pools[p]:
                    pools[p] = rng.sample(groups[p], len(groups[p]))
                case = pools[p].pop()
                starts = [0] * (batch_size // 4)
                starts.extend(
                    rng.choices(range(len(case.cells) - horizon), k=batch_size - len(starts))
                )
                yield case, horizon, starts


def training_loss(pred, target):
    # Normalize each window separately, including the low-speed tube startup.
    def relative_mse(a, b):
        axes = (-4, -3, -2, -1)
        return ((a - b).square().mean(axes) / b.square().mean(axes).clamp_min(1e-10)).mean()

    # Use both first differences in a common normalization (including plug flow).
    def gradients(x):
        return torch.cat((x.diff(dim=-2)[..., :, :-1], x.diff(dim=-1)[..., :-1, :]), dim=-3)

    return relative_mse(pred, target) + 0.1 * relative_mse(gradients(pred), gradients(target))


def train(model, training, fast):
    batch_size = 2 if fast else 8
    curriculum = ((1, 4), (2, 4)) if fast else CURRICULUM
    updates = sum(n for _, n in curriculum)
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=5e-5)
    device = training[0].grid.device
    synchronize(device)
    start = perf_counter()
    history, losses = [], []
    batches = paired_batches(training, curriculum, batch_size)
    for it, (case, horizon, starts) in enumerate(batches, 1):
        ts = torch.tensor(starts, device=device)
        target = case.cells[ts[:, None] + torch.arange(1, horizon + 1, device=device)]
        initial = collocated_to_mac(case.cells[ts])
        optimizer.zero_grad(set_to_none=True)
        states = model.rollout(initial, case.cond, case.grid, horizon, case.dt)
        pred = mac_to_collocated(states)
        loss = training_loss(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
        if it % 64 == 0 or it == updates:
            avg = torch.stack(losses).mean().item()
            history.append(dict(update=it, loss=avg, horizon=horizon))
            losses.clear()
            print(
                type(model).__name__,
                it,
                horizon,
                round(avg, 6),
                round(perf_counter() - start, 1),
                "s",
                flush=True,
            )
    synchronize(device)
    return dict(
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=perf_counter() - start,
        updates=updates,
        curriculum=curriculum,
        batch_size=batch_size,
        history=history,
    )


def vorticity(cells, grid):
    (dvdx,) = torch.gradient(cells.select(-3, 1), spacing=grid.dx, dim=-2)
    (dudy,) = torch.gradient(cells.select(-3, 0), spacing=grid.dy, dim=-1)
    return (dvdx - dudy) * grid.fluid_mask


def rms(fields):
    return fields.square().mean((-3, -2, -1)).sqrt()


@torch.no_grad()
def evaluate(case, models, examples):
    g, target = case.grid, case.cells[1:]
    initial = collocated_to_mac(case.cells[0])
    ref = case.observations[1:] if case.observations is not None else target
    energy = spectrum(target[-1])
    row = dict(**case.info(), models={})
    if g.name == "tube":
        # A divergence-free MAC velocity has constant cross-sectional flux.
        # Jensen's inequality gives a lower bound on any such prediction's error.
        means = target[:, 0].mean(-1)
        row["nrmse_flux_lower_bound"] = (
            means.std(-1, correction=0) / (2**0.5 * rms(target))
        ).tolist()
    if g.name == "cavity":
        row["observed_lid_mean"] = case.cells[0, 0, :, -1].mean().item()
    example = None
    if case.split == "ood_geo" and g.name not in examples:
        example = dict(
            case=case.name,
            lx=g.lx,
            ly=g.ly,
            fluid=g.fluid_mask.tolist(),
            fields={"reference": target[-1].tolist()},
        )
        examples[g.name] = example
    for name, model in models.items():
        model(initial, case.cond, g, case.dt)
        synchronize(g.device)
        start = perf_counter()
        states = model.rollout(initial, case.cond, g, len(target), case.dt)
        synchronize(g.device)
        ms = 1000 * (perf_counter() - start) / len(target)
        pred = mac_to_collocated(states)
        nrmse = rms(case.observe(pred) - ref) / rms(ref).clamp_min(1e-12)
        vel = rms(pred - target) / rms(target).clamp_min(1e-12)
        omega = vorticity(pred[-1] - target[-1], g)
        div = g.divergence(states).abs().amax((-2, -1))
        walls = g.solid[0], g.solid[1] | g.dirichlet[1]
        wall = max((f * mask).abs().max().item() for f, mask in zip(states, walls))
        power = spectrum(pred[-1])
        row["models"][name] = dict(
            **{f"nrmse_{k}": nrmse[k - 1].item() for k in (1, 5, 10, 40) if k <= len(target)},
            nrmse_curve=nrmse.tolist(),
            cartesian_nrmse_curve=vel.tolist(),
            vorticity_rmse=omega[g.fluid_mask].square().mean().sqrt().item(),
            divergence_max=div.max().item(),
            divergence_curve=div.tolist(),
            wall_normal_max=wall,
            spectrum_rel_l1=((power - energy).abs().sum() / energy.sum().clamp_min(1e-20)).item(),
            ms_per_frame=ms,
        )
        if example is not None:
            example["fields"][name] = pred[-1].tolist()
    # Same weights, with instantaneous trace calibration disabled at inference.
    pxd = models["pxd"]
    pxd.use_observed_bc_trace = False
    try:
        static = mac_to_collocated(pxd(initial, case.cond, g, case.dt))
        row["nominal_pxd_nrmse_1"] = (
            rms(case.observe(static) - ref[0]) / rms(ref[0]).clamp_min(1e-12)
        ).item()
    finally:
        pxd.use_observed_bc_trace = True
    print(case.name, [round(m["nrmse_curve"][-1], 5) for m in row["models"].values()], flush=True)
    return row


def summarize(rows, key):
    summary = {}
    for group in sorted({case[key] for case in rows}):
        summary[group] = {}
        for name in MODELS:
            scores = [case["models"][name] for case in rows if case[key] == group]
            summary[group][name] = {
                k: (max if k.endswith("_max") else fmean)(r[k] for r in scores)
                for k, v in scores[0].items()
                if isinstance(v, (float, int))
            }
    return summary


def run_cfdbench(root, device, fast=False):
    cases = list(load_cases(root, device, fast))
    training = [c for c in cases if c.split == "train"]
    models, budgets, examples = {}, {}, {}
    for name, cls in MODELS.items():
        torch.manual_seed(2026)
        model = cls(latent_channels=8 if fast else 48, modes=2 if fast else 4).to(device)
        budgets[name] = train(model, training, fast)
        models[name] = model.eval()
        if not fast:
            Path("checkpoints").mkdir(exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/v030_{name}.pt")
    rows = [evaluate(c, models, examples) for c in cases if c.split != "train"]
    return dict(
        source="synthetic smoke" if fast else "chen-yingfa/CFDBench, masked native 64x64",
        horizon=3 if fast else 40,
        seed=2026,
        precision="float32 network, float64 MAC and conditions",
        protocol="Paired windows, Adam cosine 8e-4 to 5e-5, norm clip 1, relative MSE velocity + 0.1 spatial differences",
        channels="Real cylinder scored against (speed, axial). Cartesian curves, spectrum and curl use a continuity-based transverse proxy. Other problems use (u,v).",
        train_cases=[c.info() for c in training],
        training=budgets,
        cases=rows,
        summary=summarize(rows, "split"),
        by_problem=summarize(rows, "problem"),
        examples=examples,
    )
