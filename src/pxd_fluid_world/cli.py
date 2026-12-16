"""Run a small CPU training, rollout and sensor-recovery benchmark."""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch import Tensor

from . import __version__
from .cfdbench import CFDBenchDataset, Sample, SyntheticCFDBenchDataset
from .elliptic_scf import MaskedEllipticSCF
from .geometry import MAC, MaskedMACGrid, collocated_to_mac, mac_to_collocated
from .inverse_sensors import run_inversion_demo
from .world_model import PxDFluidWorldModel, UnconstrainedFluidBaseline

_STEPS = 4
_EPOCHS = 2
_CASES = 4
_CHANNELS = 8


def _prepare(sample: Sample) -> tuple[MaskedMACGrid, MAC, Tensor, Tensor, float]:
    """Create a single common, divergence-free initial state for both networks."""
    x, y, cond, mask, meta = sample
    grid = MaskedMACGrid(
        *mask.shape,
        cond[4].item(),
        cond[5].item(),
        fluid_mask=mask,
        name=str(meta["problem"]),
        u_bc=cond[0].item(),
    )
    cells = torch.stack((x, y), dim=1)
    initial, _ = MaskedEllipticSCF(grid).project(collocated_to_mac(cells[0]))
    return grid, initial, cond, cells[1:], float(meta["dt"])


def _train(model: PxDFluidWorldModel, samples: list[Sample]) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    prepared = [_prepare(sample) for sample in samples]
    for _ in range(_EPOCHS):
        for grid, initial, cond, target, dt in prepared:
            optimizer.zero_grad(set_to_none=True)
            state = model(initial, cond, grid, dt)
            residual = mac_to_collocated(state) - target[0]
            loss = residual[:, grid.fluid_mask].square().mean()
            loss.backward()
            optimizer.step()


@torch.no_grad()
def _evaluate(model: PxDFluidWorldModel, samples: list[Sample]) -> dict[str, float]:
    squared = final_squared = divergence = peak_speed = 0.0
    count = final_count = 0
    model.eval()
    for sample in samples:
        grid, initial, cond, target, dt = _prepare(sample)
        trajectory = model.rollout(initial, cond, grid, len(target), dt)
        cells = mac_to_collocated(trajectory)
        errors = (cells - target)[..., grid.fluid_mask].square()
        squared += errors.sum().item()
        final_squared += errors[-1].sum().item()
        count += errors.numel()
        final_count += errors[-1].numel()
        divergence = max(divergence, grid.divergence(trajectory).abs().max().item())
        peak_speed = max(peak_speed, cells.square().sum(dim=1).max().sqrt().item())
    return {
        "divergence_linf": divergence,
        "velocity_rmse": math.sqrt(squared / count),
        "final_velocity_rmse": math.sqrt(final_squared / final_count),
        "max_speed": peak_speed,
    }


def _evaluation_cases(dataset: str, root: Path, seed: int) -> list[Sample]:
    if dataset == "synthetic":
        data = SyntheticCFDBenchDataset(
            2 * _CASES, nx=12, ny=8, steps=_STEPS, seed=seed, dtype=torch.float64
        )
        return [data[i] for i in range(_CASES, 2 * _CASES)]
    native = CFDBenchDataset(root, dtype=torch.float64, frames=_STEPS + 1)
    # Prioritize different problems, then distinct subsets, then further cases.
    chosen: dict[int, Sample] = {}
    excluded = set()
    for depth in (1, 2, 3):
        seen = set()
        for i, case in enumerate(native.cases):
            key = case.path.parts[-3:][:depth]
            if key in seen or i in excluded:
                continue
            if i not in chosen:
                preview = case.load(frames=1)[-1]
                if not preview["valid_conditions"] or preview["frames"] < _STEPS + 1:
                    excluded.add(i)
                    continue
                chosen[i] = native[i]
            seen.add(key)
            if len(chosen) == _CASES:
                return list(chosen.values())
    if not chosen:
        raise ValueError("No valid CFDBench case with at least five frames")
    return list(chosen.values())


def run_benchmark(dataset: str, root: Path, seed: int = 0) -> dict:
    """Train matched networks on the same oracle cases and evaluate free rollouts."""
    start = time.perf_counter()
    torch.manual_seed(seed)
    test = _evaluation_cases(dataset, root, seed)
    train = list(
        SyntheticCFDBenchDataset(_CASES, nx=12, ny=8, steps=1, seed=seed, dtype=torch.float64)
    )
    projected = PxDFluidWorldModel(_CHANNELS).double()
    baseline = UnconstrainedFluidBaseline(_CHANNELS).double()
    baseline.load_state_dict(projected.state_dict())
    for model in (projected, baseline):
        _train(model, train)
    report = {
        "version": __version__,
        "mode": "fast-cpu",
        "dataset": dataset,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "dtype": "float64",
        "threads": torch.get_num_threads(),
        "seed": seed,
        "parameters_per_model": sum(p.numel() for p in projected.parameters()),
        "synthetic_training_cases": len(train),
        "updates_per_model": _EPOCHS * len(train),
        "rollout_steps": _STEPS,
        "evaluation_cases": [
            {**meta, "nx": mask.shape[0], "ny": mask.shape[1], "condition": cond.tolist()}
            for _, _, cond, mask, meta in test
        ],
        "projected": _evaluate(projected, test),
        "baseline": _evaluate(baseline, test),
        "synthetic_inversion": run_inversion_demo(seed),
    }
    report["elapsed_seconds"] = time.perf_counter() - start
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fast-cpu"], default="fast-cpu")
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "cfdbench"],
        default="synthetic",
        help="evaluation set (training and inversion always use the oracle)",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/cfdbench"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="optional JSON output file")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        report = run_benchmark(args.dataset, args.data_root, args.seed)
    except FileNotFoundError as error:
        parser.error(str(error))
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
