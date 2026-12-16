"""Offline end-to-end CFDBench evaluation on an extracted trajectory."""

import json

import numpy as np

from pxd_fluid_world.cli import main


def test_native_cli_output(tmp_path, capsys):
    case = tmp_path / "tube" / "geo" / "case0001"
    case.mkdir(parents=True)
    params = dict(vel_in=0.5, density=1, viscosity=0.02, width=2, height=1, dt=0.01)
    (case / "case.json").write_text(json.dumps(params), encoding="utf-8")
    np.save(case / "u.npy", np.full((5, 6, 8), 0.5))
    np.save(case / "v.npy", np.zeros((5, 6, 8)))
    output = tmp_path / "results" / "metrics.json"
    main(["--dataset", "cfdbench", "--data-root", str(tmp_path), "--output", str(output)])
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result == json.loads(capsys.readouterr().out)
    assert result["dataset"] == "cfdbench"
    assert len(result["evaluation_cases"]) == 1
    assert result["evaluation_cases"][0]["case"] == "case0001"
    assert result["projected"]["divergence_linf"] < 1e-11
    assert result["baseline"]["divergence_linf"] > 1e-5
    assert result["synthetic_inversion"]["mu_rel_error"] < 0.05
