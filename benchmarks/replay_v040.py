"""CPU cross-check of saved GPU estimates, including a strictly downstream wake cut."""

import argparse
import json
import socket
import sys
from pathlib import Path

if __name__ == "__main__":
    if socket.gethostname().split(".")[0] in {"login01", "login02"}:
        sys.exit("Run the CPU replay locally or on a compute node")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from pxd_fluid_world import (
    LongHorizon4DVarConfig,
    PhysicalProbeSpec,
    PxDFluidWorldModelV4,
    UnconstrainedFluidBaselineV4,
    condition_vector,
    mac_to_collocated,
    make_tube_domain,
)
from pxd_fluid_world.inverse_sensors import _rollout_4dvar, restrict_mac
from inverse_v040 import curl, generate


@torch.no_grad()
def replay(name, spec):
    """Rebuild the sharp reference and fitted flows without any optimization."""
    n, ratio = spec["resolution"], spec["sample_every"]
    device = torch.device("cpu")
    probes = PhysicalProbeSpec(tuple(map(tuple, spec["probes"])))
    rows = []
    models = {}
    if name == "comparison":
        for method, cls in (
            ("PxD", PxDFluidWorldModelV4),
            ("No SCF", UnconstrainedFluidBaselineV4),
        ):
            model = cls(**spec["architecture"])
            path = Path("checkpoints") / f"v040_{method.replace(' ', '_')}.pt"
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            models[method] = model.eval()
    for case in spec["cases"]:
        mask = torch.tensor(case["truth"]["mask"], dtype=torch.bool)
        if mask[5 * len(mask) // 8 :].any():
            raise ValueError("reference obstacle extends into the far wake")
        truth = generate(
            mask,
            case["u_in"],
            case["mu"],
            device,
            spec["steps"],
            spec["dt"],
            ratio,
            probes,
            0,
        )
        ref = mac_to_collocated(truth.velocity)
        for fit in case["fits"]:
            cfg = LongHorizon4DVarConfig(**fit["config"])
            alpha = torch.tensor(fit["alpha"], dtype=torch.double)
            grid = make_tube_domain(len(alpha), len(alpha), lx=1)
            cond = condition_vector(alpha.new_tensor(fit["u_in"]), 1.0, fit["mu"], grid)
            full = _rollout_4dvar(grid, alpha, cond, spec["steps"], cfg, models.get(fit["method"]))
            states = tuple(v[cfg.substeps - 1 :: cfg.substeps] for v in full)
            cells = mac_to_collocated(restrict_mac(states, len(alpha) // n))
            record = {key: fit[key] for key in ("method", "parameterization", "sigma")}
            record["case"] = case["name"]
            for field, error in (("velocity", cells - ref), ("vorticity", curl(cells) - curl(ref))):
                square = error.square()
                check = square[..., int(0.55 * n + 0.5) :, :].mean().sqrt().item()
                expected = fit[f"wake_{field}_rmse"]
                record[f"{field}_abs_difference_at_055"] = abs(check - expected)
                record[f"{field}_rmse_at_0625"] = square[..., 5 * n // 8 :, :].mean().sqrt().item()
            rows.append(record)
            print(record, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/v040_gpu_benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/v040_wake_audit.json"))
    parser.add_argument("--section", choices=["tomography", "vortex", "comparison"])
    args = parser.parse_args()
    if args.section and args.output.name == "v040_wake_audit.json":
        parser.error("choose a separate --output for a partial replay")
    if args.output.resolve() == args.input.resolve():
        parser.error("refusing to overwrite the input report")
    report = json.loads(args.input.read_text(encoding="utf8"))
    if report["mode"] != "gpu":
        parser.error("expected a GPU run")
    torch.set_num_threads(1)
    audit = dict(
        job=report["environment"]["job"],
        torch=torch.__version__,
        device="cpu",
        description="Forward replay from rounded GPU alpha fields. Check absolute differences "
        "from GPU RMSE at x >= 0.55 and score all frames at x >= 0.625.",
    )
    for name in [args.section] if args.section else ["tomography", "vortex", "comparison"]:
        audit[name] = replay(name, report[name])
    args.output.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
