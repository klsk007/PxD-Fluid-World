"""Online warm starts for paired forward and Sternheimer pressure impulses."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from .elliptic_scf import MaskedEllipticSCF, XLSCFState
from .geometry import MaskedMACGrid


class _ImpulseNetwork:
    """Odd radial basis network trained on the most recent pressure corrections.

    Centers are unit initial residuals. Each pair of Gaussian neurons centered at
    +/-r shares opposite output weights, making the response odd. Rescaling the
    predicted correction by the residual norm preserves linearity in magnitude.
    Fit the small output system after convergence, outside the derivative graph.
    """

    def __init__(self, capacity: int):
        self.samples = deque(maxlen=capacity)

    def _features(self, inputs: Tensor) -> Tensor:
        # For unit vectors exp(-||x-r||²/2) - exp(-||x+r||²/2) = 2/e sinh(x.r).
        # Omit the common factor in both training and prediction.
        return (inputs @ self.centers.T).sinh()

    def fit(self, residual: Tensor, correction: Tensor) -> None:
        scale = residual.norm().clamp_min(1e-14)
        self.samples.append((residual.flatten() / scale, correction.flatten() / scale))
        inputs, targets = zip(*self.samples)
        self.centers = torch.stack(inputs)
        kernel = self._features(self.centers)
        kernel.diagonal().add_(1e-4)
        # A regularized positive-definite matrix of order <= capacity.
        self.weights = torch.linalg.inv_ex(kernel).inverse @ torch.stack(targets)

    def predict(self, residual: Tensor) -> Tensor:
        scale = residual.norm().clamp_min(1e-14)
        result = self._features(residual.flatten() / scale) @ self.weights
        return result.view_as(residual) * scale


@dataclass
class DualTrialStats:
    forward_iters: int = 0  # Includes flux refinement, also reported separately.
    refinement_iters: int = 0
    adjoint_iters: int = 0
    forward_attempts: int = 0
    forward_accepted: int = 0
    adjoint_attempts: int = 0
    adjoint_accepted: int = 0
    forward_solves: int = 0
    adjoint_solves: int = 0


@dataclass
class _History:
    previous: Tensor | None = None
    xl: XLSCFState | None = None
    network: _ImpulseNetwork | None = None


class _Stage:
    """One projection and its own backward pass, irrespective of autograd order."""

    def __init__(self, solver: DualInSituAdjointAccelerator, trial: DualTrialStats):
        self.solver, self.trial = solver, trial
        self.index = trial.forward_solves
        self.residual = None

    @torch.no_grad()
    def guess(self, side, rhs, level):
        solver = self.solver
        if self.trial is not solver._current:
            raise RuntimeError("Complete the adjoint inside the same trial as its forward solve")
        if solver.strategy == "cold":
            return None
        key = self.index, side
        with solver._timer("infer_ms"):
            if key not in solver._history:
                solver._history[key] = _History()
            self.slot = slot = solver._history[key]
            if solver.strategy == "xl":
                if slot.xl is None:
                    slot.xl = XLSCFState()
                return slot.xl.step_predict()
            previous = slot.previous
            if previous is None or solver.strategy == "prev":
                return previous
            if rhs.ndim != 2 or rhs.shape != previous.shape:
                raise ValueError("Dual prediction needs one fixed-size trajectory per solver")
            source = solver._gauge(rhs * solver.grid.fluid_mask)
            self.residual = solver._gauge(source - level.action(previous))
            if slot.network is None:
                return previous
            proposal = solver._gauge(previous + slot.network.predict(self.residual))
        with solver._timer("safeguard_ms"):
            error = solver._gauge(source - level.action(proposal))
            valid = proposal.isfinite().all() & error.isfinite().all()
            accept = bool(valid & (error.abs().amax() <= self.residual.abs().amax()))
            if side == "forward":
                self.trial.forward_attempts += 1
                self.trial.forward_accepted += int(accept)
            else:
                self.trial.adjoint_attempts += 1
                self.trial.adjoint_accepted += int(accept)
            return proposal if accept else previous

    @torch.no_grad()
    def record(self, side, impulse, iterations, refinement=0):
        if side == "forward":
            self.trial.forward_solves += 1
            self.trial.forward_iters += iterations + refinement
            self.trial.refinement_iters += refinement
        else:
            self.trial.adjoint_solves += 1
            self.trial.adjoint_iters += iterations
        solver = self.solver
        if solver.strategy == "cold":
            return
        slot = self.slot
        if self.residual is not None:
            with solver._timer("train_ms"):
                if slot.network is None:
                    slot.network = _ImpulseNetwork(solver.capacity)
                slot.network.fit(self.residual, impulse - slot.previous)
                self.residual = None
        with solver._timer("infer_ms"):
            if slot.xl is not None:
                slot.xl.update(impulse)
            else:
                slot.previous = impulse.detach().clone()


class DualInSituAdjointAccelerator(MaskedEllipticSCF):
    """Drop-in harmonic MG solver with trial-local forward and adjoint histories.

    Wrap a complete, uncheckpointed objective evaluation *and* backward pass
    in ``with solver.trial() as stats:``. Keep stage order fixed across optimizer
    trials and call ``reset_history()`` for a new objective. Outside a trial the
    solver behaves like a normal MaskedEllipticSCF. Neither history nor network
    training enters the Sternheimer derivative. Set profile=True for synchronized
    phase timings, including history management in infer_ms.
    """

    def __init__(
        self,
        grid: MaskedMACGrid,
        *,
        strategy: Literal["cold", "prev", "xl", "dual"] = "dual",
        capacity: int = 6,
        **options,
    ):
        if strategy not in {"cold", "prev", "xl", "dual"}:
            raise ValueError("Expected cold, prev, xl or dual")
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("Expected positive capacity")
        options.setdefault("preconditioner", "multigrid")
        options.setdefault("face_average", "harmonic")
        super().__init__(grid, **options)
        self.strategy = strategy
        self.capacity = capacity
        self._current: DualTrialStats | None = None
        self._history: dict[tuple[int, str], _History] = {}

    def reset_timings(self) -> None:
        super().reset_timings()
        self.timings.update(infer_ms=0.0, safeguard_ms=0.0, train_ms=0.0)

    def reset_history(self) -> None:
        if self._current is not None:
            raise RuntimeError("Finish the current trial before resetting")
        self._history.clear()

    def _trial_stage(self):
        return _Stage(self, self._current) if self._current is not None else None

    @contextmanager
    def trial(self):
        """Collect counts for one complete forward and reverse trajectory."""
        if self._current is not None:
            raise RuntimeError("Overlapping trials are not supported")
        self.reset_timings()
        self._current = stats = DualTrialStats()
        try:
            yield stats
            if stats.forward_solves != stats.adjoint_solves:
                raise RuntimeError("Expected one adjoint per stage. Disable checkpoint replay.")
        except BaseException:
            self._history.clear()
            raise
        finally:
            self._current = None
