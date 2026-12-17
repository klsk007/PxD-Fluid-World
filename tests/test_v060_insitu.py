"""End-to-end, independent-history cylinder tests for the coupled solver."""

import pytest
import torch

import pxd_fluid_world as fw
from pxd_fluid_world.oracle_ns2d import NS2DConfig, NS2DOracle


def _start():
    grid = fw.make_cylinder_domain(24, 12, 24, 12, 6, 6, 2)
    solver = fw.ImplicitPIMPLESolver(grid)
    cond = fw.condition_vector(torch.tensor(1.0, dtype=torch.double), 1, 4 / 50, grid)
    u, v = grid.zeros(dtype=torch.double)
    u.fill_(1)
    v[8:12, 4:7] = 0.25
    vel, phi = solver.scf.project((u, v), plan=solver.plan)
    return solver, cond, (vel, torch.zeros_like(phi))


@pytest.mark.parametrize("cfl", [5.0, 10.0])
def test_large_cfl_independent_rollouts(cfl):
    solver, cond, initial = _start()
    grid = solver.grid
    dt = cfl / float(fw.mac_to_collocated(initial[0]).abs().sum(0).max())
    references = []
    xl = fw.XLGuess(1.6)
    predictor = fw.InSituVelocityPressurePredictor(grid, fw.InSituPredictorConfig(warmup_steps=3))
    accepted = []
    for strategy in ("prev", "linear", "xl", "insitu_ml"):
        older, state = None, initial
        for i in range(6):
            rhs = fw.BDFHistory(state[0], older[0] if older else None)
            guess = state
            if strategy == "linear":
                guess = fw.linear_guess(state, older)
            elif strategy == "xl":
                guess = xl.predict(state)
            elif strategy == "insitu_ml":

                def residual(u, p):
                    return solver.evaluate_residuals(u, p, rhs, dt, cond, grid)

                guess, rec = predictor.predict(state, residual)
                accepted.append(rec.accepted)
            result, diag = solver.solve(guess, rhs, dt, cond)
            assert diag.order == (1 if i == 0 else 2)
            assert diag.continuity == float(grid.divergence(result[0]).abs().max()) < 1e-11
            assert diag.momentum <= solver.config.mom_tol
            assert diag.pressure_iters > 0
            if strategy == "prev":
                references.append(result)
                _, oracle = solver.solve(result, rhs, dt, cond)
                assert oracle.outer_iters == 0
            if strategy == "insitu_ml":
                predictor.observe(result)
            torch.testing.assert_close(result, references[i], atol=1e-6, rtol=0)
            older, state = state, result
    assert any(accepted)
    assert solver.scf.setup_count == 1
    assert len(solver.plan.level_shapes) == 2


def test_corrupted_velocity_or_pressure_reverts_to_warm_one():
    solver, cond, initial = _start()
    rhs = fw.BDFHistory(initial[0])

    def residual(u, p):
        return solver.evaluate_residuals(u, p, rhs, 5.0, cond, solver.grid)

    expected, ref = solver.solve(initial, rhs, 5.0, cond)
    u, p = initial
    for bad in ((u, p + 1e5), ((-u[0], u[1]), p), (u, p + torch.nan)):
        selected, ok = fw.ResidualSafeguard().select(bad, initial, residual)
        assert not ok and selected is initial
        actual, diag = solver.solve(selected, rhs, 5.0, cond)
        assert diag == ref
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_bdf2_residual_matches_reference_face_stencil():
    solver, cond, (u, p) = _start()
    grid = solver.grid
    older = tuple(0.95 * x for x in u)
    vel = grid.enforce_bc(tuple(1.1 * x for x in u))
    rhs = fw.BDFHistory(u, older)
    p[4, 2] = 0.1
    cfg = NS2DConfig(upwind_fraction=solver.config.upwind_fraction)
    rate = NS2DOracle(cfg)._rhs(vel, grid, cond[0], cond[2])
    expected = []
    for q, current, old, dp, dq, mask in zip(vel, u, older, grid.gradient(p), rate, grid.active):
        r = (3 * q - 4 * current + old) / 10 + dp - dq
        expected.append(r[mask].abs().max())
    mom, div = solver.evaluate_residuals(vel, p, rhs, 5.0, cond)
    torch.testing.assert_close(mom, max(expected), atol=1e-13, rtol=0)
    torch.testing.assert_close(div, grid.divergence(vel).abs().max())
    # Independently check the provisional pressure split against MG.
    solver.predictor = None
    actual, _ = solver.solve((u, p), rhs, 5.0, cond)
    other, _ = fw.ImplicitPIMPLESolver(grid).solve((u, p), rhs, 5.0, cond)
    torch.testing.assert_close(actual, other, rtol=0, atol=1e-8)


def test_bdf_variable_step_quadratic_and_failure():
    solver, cond, initial = _start()
    u, p = initial
    # Samples of q(t)=t²q(1) at t=-1,0,2. Derivative at t=2 is 4q(1).
    c, b = fw.BDFHistory(tuple(t * 0 for t in u), u, 1.0).coefficients(2.0)
    torch.testing.assert_close(4 * c * u[0] - b[0, :, :-1], 4 * u[0])
    with pytest.raises(ValueError, match="dt"):
        solver.solve((u, p), fw.BDFHistory(u), -1.0, cond)
    limited = fw.ImplicitPIMPLESolver(solver.grid, fw.ImplicitPIMPLEConfig(max_outer=1))
    with pytest.raises(RuntimeError, match="PIMPLE failed"):
        limited.solve(initial, fw.BDFHistory(u), 5.0, cond)
