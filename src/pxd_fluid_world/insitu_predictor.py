"""Online initial guesses for a single MAC trajectory.

Only converged states supply targets. The learned map is detached from the
time integrator and never changes its equations or stopping criterion.
"""

from __future__ import annotations

import warnings
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn.functional import pad

from ._insitu_dual import DualInSituAdjointAccelerator
from .geometry import MAC, MaskedMACGrid

__all__ = [
    "DualInSituAdjointAccelerator",
    "InSituPredictorConfig",
    "InSituStepRecord",
    "InSituVelocityPressurePredictor",
    "ResidualSafeguard",
]

State = tuple[MAC, Tensor]
Residuals = tuple[float | Tensor, float | Tensor]
ResidualFunction = Callable[[MAC, Tensor], Residuals]


@dataclass(frozen=True)
class ResidualSafeguard:
    """Compare both residual norms on the same equations and boundary data."""

    accept_ratio: float = 0.98
    cont_ratio: float = 1.0
    cont_floor: float = 1e-11

    def __post_init__(self):
        if not (0 < self.accept_ratio <= 1 and 0 < self.cont_ratio <= 1):
            raise ValueError("Residual acceptance ratios must lie in (0, 1]")
        if not (isfinite(self.cont_floor) and self.cont_floor >= 0):
            raise ValueError("Continuity floor must be finite and nonnegative")

    def accepts(self, ml: Residuals, prev: Residuals) -> bool:
        mom, cont, mom0, cont0 = map(float, (*ml, *prev))
        return (
            all(isfinite(r) and r >= 0 for r in (mom, cont, mom0, cont0))
            and mom <= self.accept_ratio * mom0
            and cont <= self.cont_ratio * max(cont0, self.cont_floor)
        )

    @torch.no_grad()
    def select(self, ml: State, prev: State, residual_fn: ResidualFunction) -> tuple[State, bool]:
        # Check even masked entries that the PDE operator may ignore.
        peaks = torch.stack([v.abs().amax() for u, p in (ml, prev) for v in (*u, p)])
        if torch.isfinite(peaks).all() and self.accepts(residual_fn(*ml), residual_fn(*prev)):
            return ml, True
        return prev, False


@dataclass(frozen=True)
class InSituPredictorConfig:
    warmup_steps: int = 6
    capacity: int = 32
    micro_steps: int = 1
    learning_rate: float = 0.008
    channels: int = 16
    accept_ratio: float = 0.98
    cont_ratio: float = 1.0
    cont_floor: float = 1e-11
    seed: int = 606
    cuda_graphs: bool = True

    def __post_init__(self):
        if min(self.capacity, self.micro_steps, self.channels) < 1 or self.warmup_steps < 0:
            raise ValueError("Invalid online training schedule or network width")
        if not (isfinite(self.learning_rate) and self.learning_rate > 0):
            raise ValueError("Expected a positive finite learning rate")


@dataclass
class InSituStepRecord:
    """One time step. Timings include host work and synchronized device completion."""

    attempted: bool = False
    accepted: bool = False
    infer_ms: float = 0.0
    safeguard_ms: float = 0.0
    train_ms: float = 0.0
    loss: float | None = None


def _pack(state: State) -> Tensor:
    """Keep every MAC face, including outlets, on a common padded lattice."""
    (x, y), p = state
    if p.ndim > 2 and p.numel() != p.shape[-1] * p.shape[-2]:
        raise ValueError("Use one in-situ predictor per trajectory")
    return torch.stack((pad(x, (0, 1)), pad(y, (0, 0, 0, 1)), pad(p, (0, 1, 0, 1)))).reshape(
        3, x.shape[-2], y.shape[-1]
    )


class _Stencil(nn.Module):
    """Learn gain and curvature in a two-increment temporal basis.

    Pressure coefficients are local. Spatially pooling the two velocity
    coefficients *before* mixing face fields makes the map commute with
    discrete divergence, even on the cutout around the cylinder.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(10, channels, 3, padding=1), nn.SiLU(), nn.Conv2d(channels, 4, 1)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: Tensor, d1: Tensor, d2: Tensor) -> Tensor:
        weights = self.net(features).tanh()
        velocity = weights[:, :2].mean((-1, -2), keepdim=True)
        pressure = weights[:, 2:]
        gain, curvature = torch.cat(
            (velocity[:, :, None].expand(-1, -1, 2, *pressure.shape[-2:]), pressure[:, :, None]),
            dim=2,
        ).unbind(1)
        return (1 + gain) * d1 + (0.5 + curvature) * (d1 - d2)


class _InferenceGraph:
    """Capture only forward inference, with live weights updated in-place by Adam."""

    def __init__(self, forward, inputs):
        device = inputs[0].device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            self.inputs = tuple(v.clone() for v in inputs)
            forward(*self.inputs)  # warm up cuDNN outside capture
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin()
            try:
                self.outputs = forward(*self.inputs)
            finally:
                self.graph.capture_end()
        torch.cuda.current_stream(device).wait_stream(stream)

    def run(self, inputs):
        for dest, src in zip(self.inputs, inputs, strict=True):
            if dest.shape != src.shape or dest.dtype != src.dtype:
                raise ValueError("Start a new predictor for a different shape or precision")
            dest.copy_(src)
        self.graph.replay()
        # Neither returned solutions nor replay samples may alias graph scratch.
        return tuple(v.clone() for v in self.outputs)


class InSituVelocityPressurePredictor:
    """Call predict before a step, then observe only after full convergence.

    States are ((ux, uy), pressure), with 2D fields or a singleton batch.
    Pass the new prescribed normal flux when the boundary changes. Setting
    train=False in observe freezes the network while advancing input history.
    """

    @torch.inference_mode(False)
    def __init__(
        self, grid: MaskedMACGrid, config: InSituPredictorConfig = InSituPredictorConfig()
    ):
        self.grid = grid
        self.config = config
        self.guard = ResidualSafeguard(config.accept_ratio, config.cont_ratio, config.cont_floor)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            self.model = _Stencil(config.channels).to(grid.device, torch.float32)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.buffer: deque[tuple[Tensor, Tensor]] = deque(maxlen=config.capacity)
        self._mask = pad(grid.fluid_mask.float(), (0, 1, 0, 1))
        self._speed = abs(grid.u_bc) or 1.0
        # Normalize velocity and kinematic pressure increments in units of
        # 0.1 U and 0.1 U². The final MAC combination retains solver precision.
        self._scale = self._mask.new_tensor([10 / self._speed] * 2 + [10 / self._speed**2])
        self._scale = self._scale[:, None, None]
        self._history: deque[Tensor] = deque(maxlen=2)
        self._pending: tuple[Tensor, Tensor, InSituStepRecord] | None = None
        self.steps = self.updates = 0
        self._use_graph = config.cuda_graphs and grid.device.type == "cuda"
        self._graph: _InferenceGraph | None = None
        self._delta = self._mask.new_empty(())

    def _time(self) -> float:
        if self.grid.device.type == "cuda":
            torch.cuda.synchronize(self.grid.device)
        return perf_counter() * 1000

    def _features(self, now, last, older):
        d1, d2 = now - last, last - older
        features = torch.cat(
            (
                now[:2].float() / self._speed,
                d1.float() * self._scale,
                d2.float() * self._scale,
                self._mask[None],
                self._delta.expand_as(self._mask[None]),
            )
        )
        return features, d1, d2

    def _forward(self, ux, uy, p, bx, by, last, older):
        u, flux = (ux, uy), (bx, by)
        now = _pack((u, p))
        features, d1, d2 = self._features(now, last, older)
        x, y, pressure = now + self.model(features[None], d1, d2)[0]
        x, y = x[:, :-1].reshape_as(u[0]), y[:-1].reshape_as(u[1])
        if self.grid.name in ("tube", "cylinder", "dam"):
            # For changing inlet amplitude, lift the mismatch along the old
            # solenoidal field. A non-proportional profile still goes through
            # exact BC enforcement and the same continuity check.
            trace = u[0][..., 0, :]
            mismatch = flux[0][..., 0, :] - x[..., 0, :]
            lift = (mismatch * trace).sum() / trace.square().sum().clamp_min(1e-20)
            x, y = x + lift * u[0], y + lift * u[1]
        x, y = self.grid.enforce_bc((x, y), flux)
        return now, features, x, y, pressure[:-1, :-1].reshape_as(p)

    @torch.inference_mode(False)
    @torch.no_grad()
    def predict(
        self,
        prev: State,
        residual_fn: ResidualFunction,
        inflow_delta: float = 0.0,
        bc_flux: MAC | None = None,
    ) -> tuple[State, InSituStepRecord]:
        start = self._time()
        if self._pending is not None:
            raise RuntimeError(
                "Supply the converged state via observe() before the next prediction"
            )
        rec = InSituStepRecord()
        u, p = prev
        flux = u if bc_flux is None else bc_flux
        baseline = self.grid.enforce_bc(u, flux), p
        self._delta.fill_(inflow_delta / self._speed)
        if not self.updates or len(self._history) < 2:
            now = _pack(prev)
            last = self._history[-1] if self._history else now
            older = self._history[0] if self._history else now
            self._pending = now, self._features(now, last, older)[0], rec
            rec.infer_ms = self._time() - start
            return baseline, rec

        rec.attempted = True
        inputs = (*u, p, *flux, self._history[-1], self._history[0])
        if self._use_graph and self._graph is None:
            try:
                self._graph = _InferenceGraph(self._forward, inputs)
            except RuntimeError as exc:
                warnings.warn(
                    f"CUDA inference capture failed, using eager mode: {exc}", stacklevel=2
                )
                self._use_graph = False
        result = self._graph.run(inputs) if self._graph else self._forward(*inputs)
        now, features, x, y, pressure = result
        self._pending = now, features, rec
        trial = (x, y), pressure
        end = self._time()
        rec.infer_ms = end - start
        guess, rec.accepted = self.guard.select(trial, baseline, residual_fn)
        rec.safeguard_ms = self._time() - end
        return guess, rec

    @torch.enable_grad()
    def _update(self) -> Tensor:
        # Pair the newest sample with a rotating older one from the ring.
        index = (7 * self.updates) % max(1, len(self.buffer) - 1)
        samples = (
            [self.buffer[-1], self.buffer[index]] if len(self.buffer) > 1 else [self.buffer[-1]]
        )
        features, target = (torch.stack(items) for items in zip(*samples))
        d1, d2 = features[:, 2:5], features[:, 5:8]
        pred = self.model(features, d1, d2)
        # Balance the three components and time levels through an inflow jump.
        energy = (target.square() + d1.square() + d2.square()).mean((-1, -2))
        loss = ((pred - target).square().mean((-1, -2)) / (energy + 1e-12)).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        return loss.detach()

    @torch.inference_mode(False)
    @torch.no_grad()
    def observe(self, converged: State, train: bool = True) -> InSituStepRecord:
        """Finalize the pending record, accounting for history and replay costs."""
        start = self._time()
        if self._pending is None:
            raise RuntimeError("Call predict() first")
        now, features, rec = self._pending
        self._history.append(now)
        self.steps += 1
        if train:
            target = (_pack(converged) - now).float() * self._scale
            self.buffer.append((features, target))
            if self.steps >= max(3, self.config.warmup_steps):
                for _ in range(self.config.micro_steps):
                    loss = self._update()
                rec.loss = float(loss)
        self._pending = None
        rec.train_ms = self._time() - start
        return rec
