"""Fixed v0.7 criteria. Fractions (not percentages) throughout."""

import numpy as np


def rel(value, reference):
    return abs(value - reference) / abs(reference)


def wall_error(profile, reference):
    """Compare on reference y+ points, enforcing zero at the physical wall."""
    y = reference["y_plus"]
    observed = np.interp(y, [0, *profile["y_plus"]], [0, *profile["u_plus"]])
    return float(
        np.linalg.norm(observed - reference["u_plus"]) / np.linalg.norm(reference["u_plus"])
    )


def training_gate(profile, mkm):
    metrics = dict(
        u_plus_error=wall_error(profile, mkm),
        re_tau=profile["re_tau"],
        peak_y_plus=profile["peak_y_plus"],
        u_rms_max=profile["peak_u_rms"],
        v_rms_max=max(profile["v_rms"]),
        w_rms_max=max(profile["w_rms"]),
        shear_max=max(profile["minus_uv"]),
    )
    passed = (
        metrics["u_plus_error"] <= 0.05
        and rel(metrics["re_tau"], 180) <= 0.05
        and 11 <= metrics["peak_y_plus"] <= 20
        and metrics["u_rms_max"] > 2
        and metrics["v_rms_max"] > 0.5
        and metrics["w_rms_max"] > 0.6
        and metrics["shear_max"] > 0.5
    )
    return dict(metrics, passed=bool(passed))


def channel_errors(profile, dns, mkm):
    errors = dict(re_target=rel(profile["re_tau"], 180))
    for name, ref in (("dns", dns), ("mkm", mkm)):
        errors[f"wall_{name}"] = wall_error(profile, ref)
        for key in ("cf", "re_tau", "peak_u_rms"):
            errors[f"{key}_{name}"] = rel(profile[key], ref[key])
    return errors


def score(report, model="pxd"):
    forced, cbc, wall = (report[k] for k in ("forced", "cbc", "channel"))
    results = {}

    def check(key, passed, **values):
        results[key] = dict(status="PASS" if passed else "FAIL", **values)

    hit = forced[model]
    a = hit.get("alpha")
    da = None if a is None else abs(a - forced["dns"]["alpha"])
    dk = None if a is None else abs(a - 5 / 3)
    check("slope", a is not None and da <= 0.15 and dk <= 0.20, vs_dns=da, vs_kolmogorov=dk)
    errors = {}
    for station in ("98", "171"):
        value = cbc[model].get("stations", {}).get(station, {}).get("energy")
        for ref in ("experiment", "dns"):
            target = cbc[ref]["stations"][station]["energy"]
            errors[f"{ref}_{station}"] = None if value is None else rel(value, target)
    check("decay", all(e is not None and e <= 0.08 for e in errors.values()), **errors)
    stable = all(run[model]["stable"] for run in (forced, cbc))
    peak = max(run[model]["peak_divergence"] for run in (forced, cbc)) if stable else None
    check("stability", stable and peak < 1.0e-11, stable=stable, divergence=peak)
    speed = min(run[model]["speedup"] for run in (forced, cbc))
    check("hit_speed", speed >= 25, minimum=speed)
    profile = wall[model].get("statistics")
    d = channel_errors(profile, wall["dns"]["statistics"], wall["mkm"]) if profile else {}
    check(
        "wall_law",
        bool(d) and max(d["wall_dns"], d["wall_mkm"]) <= 0.05,
        dns=d.get("wall_dns"),
        mkm=d.get("wall_mkm"),
    )
    friction = {k: v for k, v in d.items() if k.startswith(("cf_", "re_"))}
    check("friction", bool(d) and max(friction.values()) <= 0.05, **friction)
    y = profile["peak_y_plus"] if profile else None
    check(
        "peak",
        bool(d) and 11 <= y <= 20 and max(d["peak_u_rms_dns"], d["peak_u_rms_mkm"]) <= 0.12,
        y_plus=y,
        dns=d.get("peak_u_rms_dns"),
        mkm=d.get("peak_u_rms_mkm"),
    )
    check("channel_speed", wall[model]["speedup"] >= 20, speedup=wall[model]["speedup"])
    return results
