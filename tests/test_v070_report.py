"""Independent checks on the L40 archive and strict validation thresholds."""

import json
from pathlib import Path

import numpy as np
import pytest

import pxd_fluid_world as fw
from pxd_fluid_world.turb3d.dns_channel3d import mkm_reference
from pxd_fluid_world.turb3d.dns_hit3d import CBC_ENERGY

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report():
    return json.loads((ROOT / "benchmarks/v070_gpu_benchmark.json").read_text(encoding="utf8"))


def test_allocation(report):
    env = report["environment"]
    assert report["version"] == fw.__version__ == "0.7.0"
    assert report["mode"] == "gpu"
    assert env["job"] and env["device"] == "NVIDIA L40" and env["threads"] == 8
    assert env["executable"] == "/public/home/xin.chen/apps/mlip-gpu-env/bin/python"
    assert not env["node"].startswith("login")
    watch = report["gpu_watch"]
    assert watch["samples"] >= report["elapsed_s"] / watch["interval_s"] * 0.9
    assert not watch["failed_samples"] and not watch["other_compute_pids"]
    assert report["latent_shape"] == [12, 32, 32, 32] and report["state_dtype"] == "float64"


def profile_error(p, ref):
    y = ref["y_plus"]
    a = np.interp(y, [0, *p["y_plus"]], [0, *p["u_plus"]])
    return np.sqrt(np.sum((a - ref["u_plus"]) ** 2) / np.sum(np.square(ref["u_plus"])))


def test_did_not_train_on_laminarized_channel(report):
    c = report["channel"]
    cfg = c["config"]
    p = c["training_statistics"]
    assert (
        cfg["train_start"]
        == cfg["spinup_steps"] + (len(c["gates"]) - 1) * cfg["stride"] * cfg["train_steps"]
    )
    assert c["gates"][-1]["passed"] and not any(g["passed"] for g in c["gates"][:-1])
    assert c["mkm"] == mkm_reference()
    assert profile_error(p, c["mkm"]) <= 0.05 and abs(p["re_tau"] / 180 - 1) <= 0.05
    assert 11 <= p["peak_y_plus"] <= 20 and max(p["u_rms"]) > 2
    assert max(p["v_rms"]) > 0.5 and max(p["w_rms"]) > 0.6 and max(p["minus_uv"]) > 0.5
    assert (
        c["dns"]["statistics"]["bulk"] * cfg["steps"] * cfg["stride"] * cfg["dt"] / cfg["lx"] >= 2
    )


@pytest.mark.parametrize("case", ["channel", "forced", "cbc"])
def test_same_work_and_timing(report, case):
    run = report[case]
    cfg = run["config"]
    assert cfg["shape"] == ([128, 96, 128] if case == "channel" else [128] * 3)
    assert 100 <= cfg["steps"] <= 200 and cfg["stride"] >= 8
    assert cfg["outputs"][-1] == cfg["steps"] and len(cfg["outputs"]) < cfg["steps"]
    assert run["pxd"]["training"]["parameters"] == run["baseline"]["training"]["parameters"]
    for name in ("pxd", "baseline"):
        p = run[name]
        assert len(p["training"]["loss"]) == p["training"]["updates"] > 0
        assert np.isfinite(p["training"]["loss"]).all()
        assert len(p["latent_linf"]) == cfg["steps"] + 1
        assert p["decodes"] == len(cfg["outputs"])
        assert min(p["encode_s"], p["rollout_s"], p["decode_s"]) > 0
        assert p["seconds"] == pytest.approx(p["encode_s"] + p["rollout_s"] + p["decode_s"])
        assert p["speedup"] == pytest.approx(run["dns"]["seconds"] / p["seconds"])
        if p["stable"]:
            assert np.isfinite(p["latent_linf"]).all()
            assert p["peak_divergence"] == max(p["latent_divergence"], p["physical_divergence"])
        else:
            assert 0 < p["failure_step"] <= cfg["steps"]
    assert run["pxd"]["projection_ms"] > 0
    if case == "channel":
        for method in ("dns", "pxd", "baseline"):
            if "statistics" in run[method]:
                p = run[method]["statistics"]
                assert p["re_tau"] == pytest.approx(p["u_tau"] / cfg["nu"])
                assert p["cf"] == pytest.approx(2 * (p["u_tau"] / p["bulk"]) ** 2)
                assert p["peak_u_rms"] == max(p["u_rms"])
                assert p["peak_y_plus"] == p["y_plus"][np.argmax(p["u_rms"])]
    else:
        for method in ("dns", "pxd", "baseline"):
            p = run[method]
            if not p.get("stable", True):
                continue
            if case == "forced":
                k = np.arange(4, 11)
                fit = np.polyfit(np.log(k), np.log(p["spectrum"][4:11]), 1)
                assert p["alpha"] == pytest.approx(-fit[0])
                assert sum(p["spectrum"]) == pytest.approx(np.mean(p["energy"]))
            else:
                for station in (98, 171):
                    assert (
                        run["experiment"]["stations"][str(station)]["energy"] == CBC_ENERGY[station]
                    )
                    index = cfg["outputs"].index(station - 42)
                    assert sum(p["stations"][str(station)]["spectrum"]) == pytest.approx(
                        p["energy"][index]
                    )


@pytest.mark.parametrize("method", ["pxd", "baseline"])
def test_hard_criteria(report, method):
    f, d, c = (report[k] for k in ("forced", "cbc", "channel"))
    a = f[method].get("alpha")
    s = c[method].get("statistics")
    refs = (c["dns"]["statistics"], c["mkm"])
    tests = {
        "slope": a is not None and abs(a - f["dns"]["alpha"]) <= 0.15 and abs(a - 5 / 3) <= 0.2,
        "decay": d[method]["stable"]
        and all(
            abs(d[method]["stations"][i]["energy"] / d[r]["stations"][i]["energy"] - 1) <= 0.08
            for i in ("98", "171")
            for r in ("experiment", "dns")
        ),
        "stability": all(
            t[method]["stable"] and t[method]["peak_divergence"] < 1e-11 for t in (f, d)
        ),
        "hit_speed": min(t[method]["speedup"] for t in (f, d)) >= 25,
        "wall_law": s and all(profile_error(s, r) <= 0.05 for r in refs),
        "friction": s
        and abs(s["re_tau"] / 180 - 1) <= 0.05
        and all(abs(s[k] / r[k] - 1) <= 0.05 for k in ("cf", "re_tau") for r in refs),
        "peak": s
        and 11 <= s["peak_y_plus"] <= 20
        and all(abs(s["peak_u_rms"] / r["peak_u_rms"] - 1) <= 0.12 for r in refs),
        "channel_speed": c[method]["speedup"] >= 20,
    }
    card = report["scorecard" if method == "pxd" else "baseline_scorecard"]
    assert {k: v["status"] for k, v in card.items()} == {
        k: "PASS" if value else "FAIL" for k, value in tests.items()
    }
