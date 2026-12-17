"""Implicit variable-step BDF2 on a staggered MAC grid. Pressure is kinematic."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor
from torch.nn.functional import pad

from .elliptic_scf import MaskedEllipticSCF, XLSCFState
from .geometry import MAC, MaskedMACGrid

State = tuple[MAC, Tensor]


class PIMPLEConvergenceError(RuntimeError):
    def __init__(self, outer_iters, pressure_iters, mom, div):
        super().__init__(f"PIMPLE failed after {outer_iters} corrections: mom={mom:g} div={div:g}")
        self.outer_iters, self.pressure_iters = outer_iters, pressure_iters


@dataclass(frozen=True)
class ImplicitPIMPLEConfig:
    mom_tol: float = 2e-10
    cont_tol: float = 5e-12
    max_outer: int = 100
    inner_iters: int = 28
    history: int = 10
    upwind_fraction: float = 0.01
    cuda_graphs: bool = True

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.mom_tol, self.cont_tol)):
            raise ValueError("Expected positive finite residual tolerances")
        if min(self.max_outer, self.inner_iters, self.history) < 1:
            raise ValueError("Iteration counts and history must be positive")
        if not 0 <= self.upwind_fraction <= 1:
            raise ValueError("Invalid upwind fraction")


@dataclass(frozen=True)
class ImplicitStepDiagnostics:
    outer_iters: int
    momentum: float
    continuity: float
    pressure_iters: int
    order: int


@dataclass(frozen=True)
class BDFHistory:
    current: MAC
    previous: MAC | None = None
    previous_dt: float | None = None

    def coefficients(self, dt):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if self.previous is None:
            return 1 / dt, _pack(self.current) / dt
        old_dt = dt if self.previous_dt is None else self.previous_dt
        if not isfinite(old_dt) or old_dt <= 0:
            raise ValueError("previous_dt must be positive and finite")
        ratio = dt / old_dt
        c = (1 + 2 * ratio) / ((1 + ratio) * dt)
        return c, (
            (1 + ratio) * _pack(self.current) - ratio**2 / (1 + ratio) * _pack(self.previous)
        ) / dt


def _pack(pair):
    return torch.stack((pad(pair[0], (0, 1)), pad(pair[1], (0, 0, 0, 1))))


def _mac(q):
    return q[0, :, :-1], q[1, :-1, :]


def _apply(weights, q):
    d, left, right, b, t = weights
    return (
        d * q + left * q.roll(1, 1) + right * q.roll(-1, 1) + b * q.roll(1, 2) + t * q.roll(-1, 2)
    )


class _PressurePredictor:
    """Fast pressure predictor for a full pressure outlet and an interior cutout.

    On the extended rectangle the missing fluid/solid connections amount to
    a low-rank downdate A - B B^T. Cache the influence of these faces. The
    small pseudoinverse discards the isolated solid's constant mode. Only
    the provisional pressure uses this split. Flux correction always goes
    through the multigrid SCF, including on non-rectangular outlet layouts.
    """

    def __init__(self, g):
        self.grid = g

        def modes(n, h, outlet):
            d = torch.ones(n - 1, dtype=torch.double)
            a = torch.diag(pad(d, (1, 0)) + pad(d, (0, 1))) - torch.diag(d, 1) - torch.diag(d, -1)
            if outlet:
                a[-1, -1] += 2
            return tuple(t.to(g.device) for t in torch.linalg.eigh(a / h**2))

        lx, self.x = modes(g.nx, g.dx, True)
        ly, self.y = modes(g.ny, g.dy, False)
        self.inv = (lx[:, None] + ly).reciprocal()
        fluid = g.fluid_mask
        ids = torch.arange(g.nx * g.ny, device=g.device).view_as(fluid)
        a = ids[:-1][fluid[1:] != fluid[:-1]]
        b = ids[:, :-1][fluid[:, 1:] != fluid[:, :-1]]
        self.i, self.j = torch.cat((a, b)), torch.cat((a + g.ny, b + 1))
        self.scale = torch.cat(
            (
                torch.ones_like(a, dtype=torch.double) / g.dx,
                torch.ones_like(b, dtype=torch.double) / g.dy,
            )
        )
        size = self.i.numel()
        if size:
            impulses = self.inv.new_zeros((size, ids.numel()))
            row = torch.arange(size, device=g.device)
            impulses[row, self.i] = self.scale
            impulses[row, self.j] = -self.scale
            response = self._rectangle(impulses.view(-1, g.nx, g.ny)).flatten(1)
            complement = (
                torch.eye(size, device=g.device, dtype=torch.double)
                - (response[:, self.i] - response[:, self.j]) * self.scale
            )
            self.influence = torch.linalg.pinv(complement, rtol=1e-10) @ response

    def _rectangle(self, rhs):
        return self.x @ ((self.x.T @ rhs @ self.y) * self.inv) @ self.y.T

    def __call__(self, r):
        g = self.grid
        p = self._rectangle(g.divergence(_mac(r)))
        if self.i.numel():
            jump = (p.flatten()[self.i] - p.flatten()[self.j]) * self.scale
            p = p + (jump @ self.influence).view_as(p)
        p = p * g.fluid_mask
        return r + _pack(g.gradient(p)), p


class ImplicitPIMPLESolver:
    """Picard predictor and incremental pressure correction with residual minimization.

    Pass condition_vector(U, rho, mu, grid) in double precision. History holds
    converged MAC velocities in newest-first order, independently of the guess.
    """

    def __init__(self, grid: MaskedMACGrid, config: ImplicitPIMPLEConfig | None = None):
        self.grid = grid
        self.config = config or ImplicitPIMPLEConfig()
        self.scf = MaskedEllipticSCF(
            grid,
            preconditioner="multigrid",
            nu=2,
            check_interval=4,
            cuda_graphs=self.config.cuda_graphs,
        )
        self.plan = self.scf.prepare()
        self.active = _pack(grid.active)
        # Outside each dual volume, normal wall speeds are fixed MAC values.
        # Tangential no-slip uses odd reflection, outflow uses even reflection.
        available = _pack(tuple(~s for s in grid.solid))
        gx = torch.zeros_like(available, dtype=torch.float64)
        gx[1] = -1
        gx[1, grid.nx - 1, 1:-1] = torch.where(
            grid.outlet[0][-1, :-1] & grid.outlet[0][-1, 1:], 1.0, -1.0
        )
        gx[0, -1, :-1] = 1
        gy = torch.zeros_like(gx)
        gy[0] = -1
        self.neighbors = tuple(available.roll(i, axis) for axis in (1, 2) for i in (1, -1))
        self.neighbors[1][0, -1] = False
        self.ghosts = (gx.clamp_max(0), gx, gy, gy)
        self.zeros = grid.zeros(dtype=torch.float64)
        self.predictor = None
        self._graphs = {}
        if (
            grid.outlet[0][-1].all()
            and not grid.outlet[0][:-1].any()
            and not grid.outlet[1].any()
            and not grid.closed_regions
            and sum(int(grid.fluid_mask.diff(dim=i).sum()) for i in (0, 1)) <= 256
        ):
            self.predictor = _PressurePredictor(grid)

    def _operator(self, q, c, nu):
        g = self.grid
        u, v = _mac(q)
        a = 0.5 * (u[:-1] + u[1:])
        b = 0.5 * (v[:, :-1] + v[:, 1:])
        cross_u = torch.cat((a[:, :1], 0.5 * (a[:, :-1] + a[:, 1:]), a[:, -1:]), 1)
        cross_v = torch.cat((b[:1], 0.5 * (b[:-1] + b[1:]), b[-1:]), 0)
        x = _pack((u, cross_u)) / g.dx
        y = _pack((cross_v, v)) / g.dy
        ax = nu / g.dx**2 + 0.5 * self.config.upwind_fraction * x.abs()
        ay = nu / g.dy**2 + 0.5 * self.config.upwind_fraction * y.abs()
        diagonal = c + 2 * (ax + ay)
        off = []
        for w, valid, ghost in zip(
            (-0.5 * x - ax, 0.5 * x - ax, -0.5 * y - ay, 0.5 * y - ay), self.neighbors, self.ghosts
        ):
            diagonal = diagonal + w * (~valid * ghost)
            off.append(w * valid * self.active)
        return (diagonal * self.active, *off), (x, y), 2 * (ax + ay)

    def _residual(self, q, p, c, source, nu):
        op, wind, diff = self._operator(q, c, nu)
        r = _apply(op, q) + _pack(self.grid.gradient(p)) - source
        return r, op, wind, diff

    def _inputs(self, rhs_hist, dt, cond):
        c, source = rhs_hist.coefficients(dt)
        if cond.ndim != 1 or cond.numel() != 6:
            raise ValueError("Use a single six-component condition_vector")
        speed, density, mu = cond.to(source)[:3]
        return c, source * self.active, mu / density, self.grid.boundary_flux(speed)

    def evaluate_residuals(self, u_mac, p, rhs_hist, dt, cond, grid=None):
        """Infinity norms on free MAC faces and fluid cells at the imposed boundary."""
        if grid is not None and grid is not self.grid:
            raise ValueError("Inconsistent grid")
        c, source, nu, bc = self._inputs(rhs_hist, dt, cond)
        u = self.grid.enforce_bc(u_mac, bc)
        r = self._accelerated(self._defect, _pack(u), p, source.new_tensor(c), source, nu)
        return r.abs().amax(), self.grid.divergence(u).abs().amax()

    def _momentum(self, r, op, wind, diff, c):
        # Chebyshev semi-iteration on the advection-diffusion spectral ellipse.
        # The recurrence permits imaginary foci when advection dominates.
        h = diff.amax()
        b = (wind[0].abs() + wind[1].abs()).amax()
        d = c + h
        beta = (h * h - b * b) / (d + (d * d - h * h + b * b).sqrt()).square()
        scale = (1 + beta) / d
        prev = torch.zeros_like(r)
        z = -scale * r
        for _ in range(self.config.inner_iters - 1):
            prev, z = z, z + beta * (z - prev) - scale * (r + _apply(op, z))
        return z

    def _prepare(self, q, p, c, source, nu):
        r, op, wind, diff = self._residual(q, p, c, source, nu)
        solenoidal, pr = self.predictor(r)
        return r, pr, self._momentum(solenoidal, op, wind, diff, c)

    def _defect(self, *args):
        return self._residual(*args)[0]

    def _accelerated(self, op, *args):
        if not self.scf.cuda_graphs:
            return op(*args)
        if op not in self._graphs:
            # Private, stable inputs for the entire Picard stencil. Outputs
            # are consumed before the next replay and never stored in history.
            stream = torch.cuda.Stream(device=self.grid.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                inputs = tuple(t.clone() for t in args)
                op(*inputs)
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                try:
                    outputs = op(*inputs)
                finally:
                    graph.capture_end()
                self._graphs[op] = graph, inputs, outputs
            torch.cuda.current_stream().wait_stream(stream)
        graph, inputs, outputs = self._graphs[op]
        for dest, src in zip(inputs, args):
            dest.copy_(src)
        graph.replay()
        return outputs

    def _correct(self, q, z, c, nu, bc):
        # PCD approximation to the Schur inverse. The pressure convection
        # term interpolates the MAC gradient of the correction to cell centers.
        g = self.grid
        u, phi = self.scf.project(_mac(q + z), bc, plan=self.plan)
        x, y = _mac(q)
        gx, gy = g.gradient(phi)
        fx, fy = x * gx, y * gy
        dp = c * phi - nu * g.divergence(_mac(q + z))
        dp = dp + 0.5 * (fx[1:] + fx[:-1] + fy[:, 1:] + fy[:, :-1])
        return _pack(u) - q, dp

    @torch.no_grad()
    def solve(self, guess: State, rhs_hist: BDFHistory, dt: float, cond: Tensor):
        """Solve one fixed nonlinear system. Fail closed on nonconvergence."""
        g, cfg = self.grid, self.config
        c, source, nu, bc = self._inputs(rhs_hist, dt, cond)
        vel, p = guess
        if any(x.dtype != torch.float64 for x in (*vel, p, *rhs_hist.current)):
            raise TypeError("Implicit PIMPLE requires float64")
        q = _pack(g.enforce_bc(vel, bc))
        p = self.scf._gauge(p.masked_fill(~g.fluid_mask, 0.0))
        c = source.new_tensor(c)
        basis = []
        pressure_iters = 0
        for k in range(cfg.max_outer + 1):
            r = self._accelerated(self._defect, q, p, c, source, nu)
            mom, div = torch.stack((r.abs().amax(), g.divergence(_mac(q)).abs().amax())).tolist()
            if mom <= cfg.mom_tol and div <= cfg.cont_tol:
                return (_mac(q), p), ImplicitStepDiagnostics(
                    k, mom, div, pressure_iters, 1 if rhs_hist.previous is None else 2
                )
            if k == cfg.max_outer or not isfinite(mom + div):
                raise PIMPLEConvergenceError(k, pressure_iters, mom, div)
            if self.predictor is not None:
                r, pr, z = self._accelerated(self._prepare, q, p, c, source, nu)
            else:
                r, op, wind, diff = self._residual(q, p, c, source, nu)
                temp, pr = self.scf.project(_mac(-r), self.zeros, plan=self.plan)
                pressure_iters += self.scf.last_iters + self.scf.last_refinement_iters
                z = self._momentum(-_pack(temp), op, wind, diff, c)
            dq, dp = self._correct(q, z, c, nu, bc)
            dp = pr + dp
            pressure_iters += self.scf.last_iters + self.scf.last_refinement_iters
            if div > cfg.cont_tol:
                q, p = q + dq, p + dp
                basis.clear()
                continue
            # Nonlinear GCR: choose the combination of recent solenoidal
            # updates minimizing the linearized coupled momentum residual.
            dr = self._accelerated(self._defect, q + dq, p + dp, c, source, nu) - r
            scale = torch.linalg.vector_norm(dr).clamp_min(1e-30)
            basis.append((dr.flatten() / scale, dq.flatten() / scale, dp.flatten() / scale))
            basis = basis[-cfg.history :]
            a, vx, vp = (torch.stack(x) for x in zip(*basis))
            gram = a @ a.T
            gram.diagonal().add_(1e-12)
            alpha = torch.linalg.solve_ex(gram, -(a @ r.flatten())).result
            q = q + (alpha @ vx).view_as(q)
            p = p + (alpha @ vp).view_as(p)


class XLGuess:
    """One independent extended-Lagrangian auxiliary per primary field."""

    def __init__(self, omega_sq=1.0):
        self.fields = [XLSCFState(omega_sq) for _ in range(3)]

    def predict(self, prev: State) -> State:
        for aux, q in zip(self.fields, (*prev[0], prev[1])):
            aux.update(q)
        u, v, p = (aux.step_predict() for aux in self.fields)
        return (u, v), p


def linear_guess(prev: State, older: State | None) -> State:
    if older is None:
        return prev
    u, v, p = (2 * a - b for a, b in zip((*prev[0], prev[1]), (*older[0], older[1])))
    return (u, v), p
