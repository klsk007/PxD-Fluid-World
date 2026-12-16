"""Recheck held-out field tangents, probe responses and fitted wakes on CPU."""

import argparse
import json
import socket
import sys
from pathlib import Path

if __name__ == "__main__":
    if socket.gethostname().split(".")[0] in {"login01", "login02"}:
        sys.exit("Run this verification locally or on a compute node")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from inverse_v040 import curl
from pxd_fluid_world import (
    MaskedMACGrid,
    NS2DConfig,
    NS2DOracle,
    PhysicalProbeSpec,
    PxDFluidWorldModelV5,
    UnconstrainedFluidBaselineV5,
    V5AssimilationConfig,
    condition_vector,
    mac_to_collocated,
    make_tube_domain,
    rollout_v5,
)
from pxd_fluid_world.inverse_sensors import restrict_mac


def coefficients(speed, mu, grid, h):
    factor = torch.tensor([h, -h, 0.0], dtype=torch.float64).exp()
    return condition_vector(speed, 1.0, mu * factor, grid)


def compare(pair, truth, h):
    # RMS response per unit log mu. Keep the sign of the inner product.
    pred, ref = [(u[0] - u[1]).flatten() / (2 * h) for u in (pair, truth)]
    cosine = torch.dot(pred, ref) / (pred.norm() * ref.norm())
    return cosine.item(), (pred.norm() / ref.norm()).item(), ref.square().mean().sqrt().item()


@torch.no_grad()
def audit(spec):
    probes = PhysicalProbeSpec(tuple(map(tuple, spec["probes"])))
    models = {}
    for name in spec["training"]:
        cls = UnconstrainedFluidBaselineV5 if name == "No SCF" else PxDFluidWorldModelV5
        path = Path("checkpoints") / f"v050_{name.replace(' ', '_')}.pt"
        model = cls(**spec["architecture"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[name] = model.eval()
    n, steps, h = spec["resolution"], spec["steps"], spec["epsilon"]
    results = []
    for case in spec["cases"]:
        mask = torch.tensor(case["truth"]["mask"], dtype=torch.bool)
        chi = mask.double().reshape(n, 2, n, 2).mean((1, 3))
        fine = MaskedMACGrid(2 * n, 2 * n, name="tube", fluid_mask=~mask)
        oracle = NS2DOracle(
            NS2DConfig(dt=spec["fine_dt"], preconditioner="multigrid", advection_scheme="muscl")
        )
        cond = coefficients(case["u_in"], case["mu"], fine, h)
        state = oracle.initial_state(cond, fine)
        truth = tuple(t[:, 1::2] for t in oracle.rollout(state, cond, fine, steps * 2))
        actual = probes.sample(truth, fine)
        ref = mac_to_collocated(restrict_mac(truth, 2))
        for fit in case["fits"]:
            method = fit["method"]
            model = models.get(method)
            cfg = V5AssimilationConfig(**{**fit["config"], "cuda_graphs": False})
            f = cfg.pixel_factor
            grid = make_tube_domain(n * f, n * f, lx=1)
            origin = fit if cfg.fixed_init else case
            cond = coefficients(origin["u_in"], origin["mu"], grid, h)
            alpha = 1 - (1 - cfg.alpha_min) * chi.repeat_interleave(f, 0).repeat_interleave(f, 1)
            if cfg.fixed_init:
                alpha.fill_(
                    cfg.alpha_min
                    + (1 - cfg.alpha_min) * alpha.new_tensor(cfg.initial_logit).sigmoid()
                )
            # Third member of the batch replays the final fit at the saved permeability.
            fitted = alpha.new_tensor(fit["alpha"])
            batch = torch.stack([alpha, alpha, fitted])
            cond[2] = condition_vector(alpha.new_tensor(fit["u_in"]), 1.0, fit["mu"], grid)
            series = rollout_v5(grid, batch, cond, steps, cfg, model)
            native = tuple(t[:, f - 1 :: f] for t in series)
            pred = probes.sample(native, grid)
            cells = mac_to_collocated(restrict_mac(native, f))
            pc, pr, rms = compare(pred, actual, h)
            fc, fr, _ = compare(cells, ref, h)
            row = dict(
                case=case["name"],
                method=method,
                probe_cosine=pc,
                probe_norm_ratio=pr,
                sharp_probe_tangent_rms=rms,
                field_cosine_delta=abs(fc - fit["mu_cosine"]),
                field_ratio_delta=abs(fr - fit["mu_norm_ratio"]),
            )
            for key, error in (
                ("velocity", cells[2] - ref[2]),
                ("vorticity", curl(cells[2]) - curl(ref[2])),
            ):
                value = error[..., 5 * n // 8 :, :].square().mean().sqrt().item()
                row[key + "_rmse_delta"] = abs(value - fit["wake_" + key + "_rmse"])
            results.append(row)
        print("Replayed", case["name"], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/v050_gpu_benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/v050_probe_audit.json"))
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf8"))
    if report["mode"] != "gpu" or args.output.resolve() == args.input.resolve():
        parser.error("Use a GPU report as input and a separate output file")
    torch.set_num_threads(1)
    result = dict(
        job=report["environment"]["job"],
        torch=torch.__version__,
        device="cpu",
        description="Central log-mu responses sampled at native probe sites. "
        "Field and wake deltas are absolute CPU vs GPU differences.",
        rows=audit(report["matrix"]),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
