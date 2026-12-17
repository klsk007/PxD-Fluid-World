"""Million-cell experiment. Run only via run_gpu_v070.sh on one idle L40."""

import json
import math
import os
import platform
import socket
import sys
import threading
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

if socket.gethostname().split(".")[0] in {"login01", "login02"}:
    sys.exit("Submit via jsub on an L40 compute node")

import torch

from pxd_fluid_world import __version__
from pxd_fluid_world.turb3d.dns_channel3d import (
    ChannelDNS,
    compute_channel_statistics,
    mkm_reference,
)
from pxd_fluid_world.turb3d.dns_hit3d import (
    CBC_DT,
    CBC_ENERGY,
    CBC_NU,
    HIT3D,
    cbc_spectrum,
    inertial_slope,
)
from pxd_fluid_world.turb3d.latent_world_3d import (
    PxD3DLatentWorldModel,
    Unconstrained3DLatentBaseline,
)
from run_v030_gpu_bench import GPUWatch
from v070_validation import score, training_gate

DTYPE = torch.float64
DEVICE = "cuda:0"
UPDATES = 128


def now():
    torch.cuda.synchronize()
    return perf_counter()


class Replay:
    """Warm up and capture one time step, using fixed input storage for replay."""

    def __init__(self, step, *state):
        self.state = tuple(x.clone() for x in state)

        def advance():
            updated = step(*self.state)
            for x, y in zip(self.state, updated, strict=True):
                x.copy_(y)

        # The caller runs on a non-default stream. Capture doesn't execute
        # kernels, so all advancing warmups operate on disposable copies.
        for _ in range(3):
            advance()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            advance()
        self.reset(*state)

    def reset(self, *state):
        for x, src in zip(self.state, state, strict=True):
            x.copy_(src)

    def advance(self, n):
        for _ in range(n):
            self.graph.replay()
        return self.state[0]


def loss_fn(model, start, target, dt, steps, channel):
    z = model.encode(start)
    end = model.rollout_latent(z, dt, steps)
    prediction = model.decode(end)
    with torch.no_grad():
        goal = model.encode(target)[:, :3]
        drift = (goal - z[:, :3]).square().mean()
    coarse = (end[:, :3] - goal).square().mean() / drift.clamp_min(1e-8)
    if channel:

        def rms(x):
            return (x.var(dim=(2, 4), correction=0) + 1e-12).sqrt()

        scale = rms(target)
        profile = (rms(prediction) - scale).square().mean() / scale.square().mean()
        norm = scale.square().mean()
    else:
        norm = target.square().mean()
        profile = (prediction.square().mean() / norm - 1).square()
    physical = (prediction - target).square().mean() / norm
    return physical + 0.5 * profile + 0.25 * coarse


def fit(model, frames, config):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    history = []
    rejected = []
    t = now()
    for i in range(UPDATES):
        # Identical deterministic start times and horizon curriculum in both arms.
        steps = (1, 2, 4, 8)[i // (UPDATES // 4)]
        j = (i * 37 + 3) % (len(frames) - steps)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(
            model,
            frames[j][None],
            frames[j + steps][None],
            config["dt"] * config["stride"],
            steps,
            config["system"] == "channel",
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not (torch.isfinite(norm) and torch.isfinite(loss)):
            # Keep the last finite weights. Never send nonfinite values to Adam.
            print("Rejected nonfinite gradient or loss", type(model).__name__, i, steps, j)
            rejected.append(dict(iteration=i, horizon=steps, start=j))
            continue
        opt.step()
        history.append(loss.item())
        if (i + 1) % 32 == 0:
            print(type(model).__name__, i + 1, "loss", history[-1], "seconds", round(now() - t, 2))
    model.eval()
    return dict(
        loss=history,
        updates=len(history),
        rejected=rejected,
        seconds=now() - t,
        parameters=sum(p.numel() for p in model.parameters()),
    )


def plane(x):
    return x.detach().cpu().numpy().round(5).tolist()


def slice_data(dns, u, config):
    if config["system"] == "channel":
        j = int(torch.argmin(((dns.y + 1) * 180 - 15).abs()))
        stream = u[0, :, j, :]
        return dict(streak=plane(stream - stream.mean()), plane_y=float(dns.y[j]))
    if config["forcing"]:
        return dict(vorticity=plane(dns.vorticity(u)[2, :, :, 64]))
    return {}


def diagnose(dns, frames, indices, config):
    data = {}
    data.update(slice_data(dns, frames[-1], config))
    data["first_output"] = slice_data(dns, frames[0], config)
    data["physical_divergence"] = max(float(dns.divergence(u).abs().amax()) for u in frames)
    if config["system"] == "channel":
        stats = compute_channel_statistics(torch.stack(frames), dns)
        if math.isfinite(stats["re_tau"]) and stats["re_tau"] > 0 and math.isfinite(stats["cf"]):
            data["statistics"] = stats
        else:
            data["invalid_wall_units"] = True
    else:
        data["energy"] = [float(dns.kinetic_energy(u)) for u in frames]
        spectra = torch.stack([dns.spectrum(u) for u in frames])
        data["final"] = dns.diagnostics(frames[-1])
        if config["forcing"]:
            data["spectrum"] = spectra.mean(0).tolist()
            data["alpha"] = float(inertial_slope(spectra.mean(0), 4, 10))
        else:
            data["stations"] = {
                str(i + 42): dict(energy=e, spectrum=s.tolist())
                for i, e, s in zip(indices, data["energy"], spectra, strict=True)
                if i in (56, 129)
            }
    return data


@torch.no_grad()
def evaluate(model, initial, dns, config, dns_seconds):
    dt = config["dt"] * config["stride"]
    indices = config["outputs"]
    n = config["steps"]
    z0 = model.encode(initial[None])
    graph = Replay(lambda z: (model.step_latent(z, dt),), z0)
    model.decode(z0)
    # Synchronized, steady-state wall times on the same stream and device.
    t0 = now()
    graph.reset(model.encode(initial[None]))
    t1 = now()
    requested = []
    for i in range(1, n + 1):
        z = graph.advance(1)
        if i in indices:
            requested.append(z.clone())
    t2 = now()
    fields = [model.decode(z)[0] for z in requested]
    t3 = now()
    elapsed = t3 - t0
    data = dict(
        encode_s=t1 - t0,
        rollout_s=t2 - t1,
        decode_s=t3 - t2,
        seconds=elapsed,
        speedup=dns_seconds / elapsed,
        decodes=len(fields),
    )
    # Replay from the identical seed outside timing for per-step checks.
    graph.reset(z0)
    peak = []
    maxima = []
    for i in range(n + 1):
        z = graph.advance(int(i > 0))
        peak.append(model.latent_divergence(z).abs().amax())
        maxima.append(z.abs().amax())
    trace = torch.stack(maxima).tolist()
    data["latent_linf"] = [x if math.isfinite(x) else None for x in trace]
    failures = [i for i, x in enumerate(trace) if not math.isfinite(x) or x >= 100 * trace[0]]
    failures.extend(i for i, x in zip(indices, fields) if not bool(torch.isfinite(x).all()))
    data["stable"] = not failures
    if data["stable"]:
        data.update(diagnose(dns, fields, indices, config))
        data["latent_divergence"] = float(torch.stack(peak).amax())
        data["peak_divergence"] = max(data["physical_divergence"], data["latent_divergence"])
    else:
        data["peak_divergence"] = None
        data["failure_step"] = min(failures)
        if min(failures) > indices[0]:
            data["first_output"] = slice_data(dns, fields[0], config)
            data["first_latent_divergence"] = float(peak[indices[0]])
    if type(model) is PxD3DLatentWorldModel:
        project = Replay(lambda z: (model.project_latent(z),), z0)
        t = now()
        project.advance(200)
        data["projection_ms"] = (now() - t) * 1000 / 200
    return data


def compare(case, record, frames, initial, dns, save):
    cfg = record["config"]
    for name, cls in (("pxd", PxD3DLatentWorldModel), ("baseline", Unconstrained3DLatentBaseline)):
        torch.manual_seed(707)
        model = cls(
            system=cfg["system"],
            shape=tuple(initial.shape[-3:]),
            channels=12,
            latent_shape=(32, 32, 32),
            nu=cfg["nu"],
            forcing=cfg["forcing"],
            device=DEVICE,
            dtype=DTYPE,
        )
        training = fit(model, frames, cfg)
        torch.save(model.state_dict(), f"checkpoints/{case}_{name}.pt")
        result = evaluate(model, initial, dns, cfg, record["dns"]["seconds"])
        record[name] = dict(training=training, **result)
        print(case, name, {k: v for k, v in result.items() if not isinstance(v, (list, dict))})
        save()
        del model
    assert record["pxd"]["training"]["parameters"] == record["baseline"]["training"]["parameters"]


def run_hit(report, case, save):
    forced = case == "forced"
    n, stride = (128 if forced else 129), 8
    outputs = (
        list(range(8, 129, 8))
        if forced
        else [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 129]
    )
    dt = 0.004 if forced else CBC_DT
    nu, forcing = (0.005, 0.6) if forced else (CBC_NU, 0.0)
    cfg = dict(
        system="hit",
        shape=[128] * 3,
        nu=nu,
        forcing=forcing,
        dt=dt,
        steps=n,
        stride=stride,
        outputs=outputs,
        train_steps=64 if forced else 129,
        spinup_steps=1280 if forced else 0,
    )
    record = report[case] = dict(config=cfg)
    dns = HIT3D(n=128, nu=nu, forcing=forcing, device=DEVICE, dtype=DTYPE)
    q = dns.fft(dns.initialize(seed=1))
    graph = Replay(lambda x: (dns.step_hat(x, dt),), q)
    if forced:
        cfg["fit_shells"] = [4, 10]
        record["spinup"] = []
        for i in range(10):
            u = dns.ifft(graph.advance(128))
            diag = dns.diagnostics(u)
            print("forced spin", (i + 1) * 128, diag)
            record["spinup"].append(diag)
    else:
        record["experiment"] = dict(stations={})
        for station, energy in CBC_ENERGY.items():
            k, e = cbc_spectrum(station)
            record["experiment"]["stations"][str(station)] = dict(
                energy=energy, k=k.tolist(), spectrum=e.tolist()
            )
    train = [dns.ifft(graph.state[0])]
    for _ in range(cfg["train_steps"]):
        train.append(dns.ifft(graph.advance(stride)))
    initial = train[-1] if forced else dns.initialize(seed=2)
    record["initial"] = dict(**dns.diagnostics(initial), spectrum=dns.spectrum(initial).tolist())
    t = now()
    graph.reset(dns.fft(initial))
    fields = []
    for i in range(1, n + 1):
        q = graph.advance(stride)
        if i in outputs:
            fields.append(dns.ifft(q))
    seconds = now() - t
    del graph
    record["dns"] = dict(seconds=seconds, **diagnose(dns, fields, outputs, cfg))
    print(case, "DNS", seconds, record["dns"]["final"], record["dns"].get("alpha"))
    save()
    del fields
    compare(case, record, train, initial, dns, save)


def run_channel(report, save):
    stride, n, train_n, spin = 20, 160, 80, 6400
    outputs = list(range(8, n + 1, 8))
    dns = ChannelDNS(device=DEVICE, dtype=DTYPE, dt=0.0003)
    cfg = dict(
        system="channel",
        shape=dns.shape,
        nu=dns.nu,
        forcing=1.0,
        dt=dns.dt,
        lx=dns.lx,
        lz=dns.lz,
        stretch=dns.stretch,
        steps=n,
        stride=stride,
        outputs=outputs,
        train_steps=train_n,
        spinup_steps=spin,
        seed=17,
    )
    ref = mkm_reference()
    record = report["channel"] = dict(config=cfg, mkm=ref, gates=[], spinup=[])
    u, history = dns.step(dns.turbulent(seed=cfg["seed"]))
    graph = Replay(dns.step, u, history)
    for i in range(spin // 400):
        u = graph.advance(400 - int(i == 0))
        stats = compute_channel_statistics(u, dns)
        check = training_gate(stats, ref)
        print("channel spin", 400 * (i + 1), check)
        record["spinup"].append(check)
        if not math.isfinite(stats["re_tau"]):
            raise RuntimeError("Unstable channel DNS")
    # Successive non-overlapping windows. Never optimize on a rejected window.
    for window in range(16):
        train = [u.clone()]
        for _ in range(train_n):
            u = graph.advance(stride)
            train.append(u.clone())
        profile = compute_channel_statistics(torch.stack(train[::4]), dns)
        gate = training_gate(profile, ref)
        record["gates"].append(gate)
        print("channel gate", window, gate)
        save()
        if gate["passed"]:
            break
    else:
        raise RuntimeError("DNS failed pre-training turbulence checks")
    cfg["train_start"] = spin + window * train_n * stride
    record["training_statistics"] = profile
    t = now()
    fields = []
    for i in range(1, n + 1):
        u = graph.advance(stride)
        if i in outputs:
            fields.append(u.clone())
    seconds = now() - t
    del graph
    record["dns"] = dict(seconds=seconds, **diagnose(dns, fields, outputs, cfg))
    print("channel DNS", seconds, training_gate(record["dns"]["statistics"], ref))
    save()
    del fields
    compare("channel", record, train, train[-1], dns, save)


def main():
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
    if not job or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA L40":
        sys.exit("Use jsub -q gpu -gpgpu 1 -n 8 on one L40")
    watch = GPUWatch()
    watch.sample()
    if watch.other_pids:
        sys.exit(f"Occupied GPU: {watch.status()}")
    worker = threading.Thread(target=watch.monitor, daemon=True)
    worker.start()
    torch.set_num_threads(8)
    torch.manual_seed(707)
    t = perf_counter()
    env = dict(
        device=torch.cuda.get_device_name(0),
        node=socket.gethostname(),
        job=job,
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        python=platform.python_version(),
        executable=sys.executable,
        threads=torch.get_num_threads(),
        started=datetime.now(timezone.utc).isoformat(),
    )
    report = dict(
        version=__version__,
        source_sha256={
            str(path): sha256(path.read_bytes()).hexdigest()
            for path in [
                Path("benchmarks/run_gpu_v070.sh"),
                Path("benchmarks/run_v070_gpu_bench.py"),
                Path("benchmarks/v070_validation.py"),
                Path("benchmarks/run_v030_gpu_bench.py"),
                *sorted(Path("src/pxd_fluid_world/turb3d").glob("*.py")),
            ]
        },
        mode="gpu",
        environment=env,
        state_dtype="float64",
        neural_dtype="float32",
        latent_shape=[12, 32, 32, 32],
    )
    print(env)
    Path("checkpoints").mkdir(exist_ok=True)
    path = Path("benchmarks/v070_gpu_benchmark.json")

    def save():
        elapsed = now() - t
        watch.sample()
        report.update(elapsed_s=elapsed, gpu_watch=watch.status())
        print("Checkpoint", round(elapsed, 1), "s", watch.status())
        if watch.other_pids or watch.failures:
            sys.exit(f"Exclusivity failure: {watch.status()}")
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
        tmp.replace(path)

    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            run_channel(report, save)
            for case in ("forced", "cbc"):
                run_hit(report, case, save)
            report["scorecard"] = score(report)
            report["baseline_scorecard"] = score(report, "baseline")
            print(report["scorecard"])
    finally:
        watch.stop.set()
        worker.join()
    save()


if __name__ == "__main__":
    main()
