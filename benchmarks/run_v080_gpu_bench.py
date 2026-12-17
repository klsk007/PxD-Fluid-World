"""One allocated L40, three calibrated references, two matched arms per case."""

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

if socket.gethostname().split(".")[0].startswith("login"):
    sys.exit("Submit via jsub on an L40 compute node")

import torch

from pxd_fluid_world import __version__
from pxd_fluid_world.turb3d import (
    HIT3D,
    ChannelDNS,
    PxD3DLatentWorldModel,
    Unconstrained3DLatentBaseline,
    cbc_spectrum,
    compute_channel_statistics,
    inertial_slope,
    mkm_reference,
)
from pxd_fluid_world.turb3d.dns_hit3d import CBC_DT, CBC_ENERGY, CBC_NU
from pxd_fluid_world.turb3d.losses import physics_losses
from run_v030_gpu_bench import GPUWatch
from run_v070_gpu_bench import DEVICE, DTYPE, Replay, diagnose, evaluate, now
from v070_validation import score, training_gate

HORIZONS = [1, 4, 8, 16, 32]
PER_STAGE = 128
LR = 0.001
WEIGHTS = {
    "hit": dict(
        velocity=0.12,
        log_spectrum=1.0,
        energy=16.0,
        enstrophy=0.4,
        tail=0.04,
        latent=0.15,
        resolved_energy=3.0,
    ),
    "channel": dict(
        velocity=0.1,
        mean_profile=8.0,
        wall_shear=4.0,
        reynolds=2.0,
        horizontal_spectrum=0.3,
        latent=0.15,
    ),
}


def objective(model, start, target, dt, horizon, weights):
    ae = model.autoencoder
    z = model.encode(start)
    end = model.rollout_latent(z, dt, horizon)
    # One terminal decode, irrespective of curriculum depth.
    terms = physics_losses(model.decode(end), target, ae.fine)
    with torch.no_grad():
        goal = model.encode(target)[:, :3]
        if ae.channel:
            scale = goal.var((2, 4), correction=0).mean()
        else:
            scale = goal.square().mean()
    terms["latent"] = (end[:, :3] - goal).square().mean() / scale.clamp_min(1e-10)
    if not ae.channel:
        terms["resolved_energy"] = (end[:, :3].square().mean() / scale - 1).square()
    assert terms.keys() == weights.keys()
    return sum(value * weights[key] for key, value in terms.items())


def fit(model, frames, cfg, save):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, PER_STAGE * len(HORIZONS), eta_min=LR * 0.05
    )
    dt = cfg["dt"] * cfg["stride"]
    history, rejected = [], []
    start = now()
    model.fit_moments(frames, dt)
    for horizon in HORIZONS:
        for step in range(PER_STAGE):
            # Same deterministic windows in the two arms. A nonfinite
            # gradient never reaches Adam. Record any replacement window.
            for retry in range(len(frames) - horizon):
                i = (len(history) * 37 + 3 + retry) % (len(frames) - horizon)
                opt.zero_grad(set_to_none=True)
                loss = objective(
                    model, frames[i][None], frames[i + horizon][None], dt, horizon, cfg["weights"]
                )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if bool(torch.isfinite(norm) & torch.isfinite(loss)):
                    break
                rejected.append(dict(iteration=len(history), horizon=horizon, start=i))
            else:
                raise RuntimeError(f"No finite training window at horizon {horizon}")
            opt.step()
            scheduler.step()
            history.append(loss.item())
            if (step + 1) % 32 == 0:
                print(
                    type(model).__name__,
                    len(history),
                    horizon,
                    "loss",
                    history[-1],
                    "seconds",
                    round(now() - start, 2),
                    "rejected",
                    len(rejected),
                )
        save()
    model.eval()
    return dict(
        loss=history,
        updates=len(history),
        rejected=rejected,
        seconds=now() - start,
        parameters=sum(p.numel() for p in model.parameters()),
        flux_coefficients=model.closure.flux.tolist(),
    )


def compare(case, record, frames, initial, dns, save):
    cfg = record["config"]
    wall = case == "channel"
    cfg.update(
        latent_shape=[24, 32, 48 if wall else 32, 32],
        curriculum=HORIZONS,
        updates_per_stage=PER_STAGE,
        lr=LR,
        optimizer="AdamW",
        schedule="cosine",
        weights=WEIGHTS[cfg["system"]],
        model_seed=707,
    )
    for name, cls in (("pxd", PxD3DLatentWorldModel), ("baseline", Unconstrained3DLatentBaseline)):
        torch.manual_seed(cfg["model_seed"])
        model = cls.v080(
            system=cfg["system"], nu=cfg["nu"], forcing=cfg["forcing"], device=DEVICE, dtype=DTYPE
        )
        digest = sha256()
        for p in model.parameters():
            digest.update(p.detach().cpu().numpy().tobytes())
        training = fit(model, frames, cfg, save)
        training["initial_sha256"] = digest.hexdigest()
        torch.save(model.state_dict(), f"checkpoints/{case}_{name}.pt")
        result = evaluate(model, initial, dns, cfg, record["dns"]["seconds"])
        record[name] = dict(training=training, **result)
        print(case, name, {k: v for k, v in result.items() if not isinstance(v, (list, dict))})
        if "statistics" in result:
            print(name, training_gate(result["statistics"], record["mkm"]))
        save()
        del model
    for key in ("parameters", "updates", "initial_sha256"):
        assert record["pxd"]["training"][key] == record["baseline"]["training"][key]


def forecast(dns, graph, initial, cfg):
    t = now()
    graph.reset(dns.fft(initial))
    fields = []
    for i in range(1, cfg["steps"] + 1):
        q = graph.advance(cfg["stride"])
        if i in cfg["outputs"]:
            fields.append(dns.ifft(q))
    seconds = now() - t
    return dict(seconds=seconds, **diagnose(dns, fields, cfg["outputs"], cfg))


def trajectory(dns, graph, cfg):
    frames = [dns.ifft(graph.state[0])]
    for _ in range(cfg["train_steps"]):
        frames.append(dns.ifft(graph.advance(cfg["stride"])))
    return frames


def initial_stats(dns, u):
    return dict(**dns.diagnostics(u), spectrum=dns.spectrum(u).tolist())


def run_forced(report, save):
    cfg = dict(
        system="hit",
        shape=[128] * 3,
        dt=0.004,
        steps=128,
        stride=8,
        train_steps=128,
        spinup_steps=2048,
        outputs=list(range(8, 129, 8)),
        fit_shells=[4, 10],
        forcing=1.9,
        forcing_type="constant K, 0 < |k| <= 2",
        seed=1,
    )
    record = report["forced"] = dict(config=cfg, calibration=[])
    # Adjust viscosity only in the DNS calibration, with fixed K and seed.
    # No model is fitted or evaluated until the reference has been fixed.
    nu = 0.0041
    best = None
    for trial in range(5):
        dns = HIT3D(n=128, nu=nu, forcing=0, device=DEVICE, dtype=DTYPE)
        seed = HIT3D(n=128, nu=nu, forcing=0.6, device=DEVICE, dtype=DTYPE)
        q = dns.fft(seed.initialize(cfg["seed"])) * math.sqrt(cfg["forcing"] / 1.5)
        del seed
        graph = Replay(lambda x: (dns.thermostat(dns.step_hat(x, cfg["dt"]), cfg["forcing"]),), q)
        spinup = []
        for i in range(cfg["spinup_steps"] // 256):
            diag = dns.diagnostics(dns.ifft(graph.advance(256)))
            print("forced spin", nu, (i + 1) * 256, diag)
            spinup.append(diag)
        train = trajectory(dns, graph, cfg)
        initial = train[-1]
        diagnostics = initial_stats(dns, initial)
        result = forecast(dns, graph, initial, cfg)
        del graph
        alpha = result["alpha"]
        drift = max(abs(x / diagnostics["energy"] - 1) for x in result["energy"])
        train_e = torch.stack([dns.spectrum(u) for u in train[8::8]]).mean(0)
        trial_stats = dict(
            nu=nu, alpha=alpha, max_drift=drift, train_alpha=float(inertial_slope(train_e))
        )
        print("forced reference", trial_stats)
        record["calibration"].append(trial_stats)
        save()
        if best is None or abs(alpha - 1.725) < best[0]:
            best = abs(alpha - 1.725), dns, train, result, diagnostics, spinup, trial_stats
        del train
        if 1.67 <= alpha <= 1.78 and drift < 0.04:
            break
        nu = max(0.0035, min(0.0052, nu * math.exp(0.6 * (1.725 - alpha))))
        if nu == dns.nu:
            nu += (-1) ** trial * 0.00008
    _, dns, train, result, diagnostics, spinup, selected = best
    cfg["nu"] = dns.nu
    record.update(dns=result, spinup=spinup, initial=diagnostics, selected=selected)
    save()
    compare("forced", record, train, train[-1], dns, save)


def condition_cbc(dns, graph, seed, power, spin):
    q = dns.cbc_initial_hat(seed, power)
    target = dns._spectrum_hat(q)
    graph.reset(q)
    for i in range(0, spin, 32):
        evolved = graph.advance(min(32, spin - i))
        graph.reset(dns.match_shells(evolved, target))
    return dns.ifft(graph.state[0])


def run_cbc(report, save):
    cfg = dict(
        system="hit",
        shape=[128] * 3,
        nu=CBC_NU,
        forcing=0.0,
        dt=CBC_DT,
        steps=129,
        stride=8,
        outputs=[*range(8, 121, 8), 129],
        train_steps=129,
        train_seed=1,
    )
    record = report["cbc"] = dict(config=cfg, calibration=[], experiment=dict(stations={}))
    for station, energy in CBC_ENERGY.items():
        k, e = cbc_spectrum(station)
        record["experiment"]["stations"][str(station)] = dict(
            energy=energy, k=k.tolist(), spectrum=e.tolist()
        )
    dns = HIT3D(n=128, nu=cfg["nu"], forcing=0, device=DEVICE, dtype=DTYPE)
    graph = Replay(lambda x: (dns.step_hat(x, cfg["dt"]),), dns.fft(dns.initialize(seed=1)))
    best = None
    # At fixed viscosity, free evolution and shell totals, vary preparation
    # of the unknown phases and within-shell populations. Calibration uses
    # experimental energies, never model results. Record even failed trials.
    for seed in (2, 3, 4):
        power, spin = 6.0, 96
        for attempt in range(5):
            initial = condition_cbc(dns, graph, seed, power, spin)
            result = forecast(dns, graph, initial, cfg)
            err = [result["stations"][str(s)]["energy"] / CBC_ENERGY[s] - 1 for s in (98, 171)]
            trial = dict(seed=seed, radial_power=power, spinup_steps=spin, signed_errors=err)
            record["calibration"].append(trial)
            print("CBC reference", trial)
            save()
            worst = max(map(abs, err))
            if best is None or worst < best[0]:
                best = worst, trial, result, initial
            if worst < 0.059:
                break
            # More initial cascade reduces early excess K. Shifting the
            # sub-bin population inward preferentially slows late decay.
            change = max(-8, min(8, (err[0] - err[1] - 0.035) * 75))
            power = round(max(-3, min(28, power + change)), 3)
            spin = round(max(0, min(480, spin + 1200 * (err[0] - 0.02) + 7 * change)))
            if (power, spin) == (trial["radial_power"], trial["spinup_steps"]):
                break
        if best[0] < 0.059:
            break
    worst, trial, result, initial = best
    cfg.update({k: trial[k] for k in ("seed", "spinup_steps", "radial_power")})
    record.update(dns=result, initial=initial_stats(dns, initial), reference_passed=worst < 0.06)
    condition_cbc(dns, graph, cfg["train_seed"], cfg["radial_power"], cfg["spinup_steps"])
    train = trajectory(dns, graph, cfg)
    del graph
    record["training_energy"] = [float(dns.kinetic_energy(u)) for u in train]
    save()
    compare("cbc", record, train, initial, dns, save)


def run_channel(report, save):
    stride, n, train_n, spin = 20, 160, 120, 5600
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
                Path("benchmarks/run_gpu_v080.sh"),
                Path("benchmarks/run_v080_gpu_bench.py"),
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
    )
    print(env)
    Path("checkpoints").mkdir(exist_ok=True)
    path = Path("benchmarks/v080_gpu_benchmark.json")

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
            run_forced(report, save)
            run_cbc(report, save)
            report["scorecard"] = score(report)
            report["baseline_scorecard"] = score(report, "baseline")
            print(report["scorecard"])
    finally:
        watch.stop.set()
        worker.join()
    save()


if __name__ == "__main__":
    main()
