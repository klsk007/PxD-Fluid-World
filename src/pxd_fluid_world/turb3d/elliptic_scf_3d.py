"""Finite-volume pressure impulses on masked three-dimensional MAC grids.

Full face arrays include both ends of their staggered axis. The normal
velocities at the two x ends are prescribed and must balance per connected
component. Solid and lateral wall fluxes vanish. The transport discretization
supplies the tangential no-slip condition.
"""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.nn.functional import pad

MAC3D = tuple[Tensor, Tensor, Tensor]
_PADS = ((0, 0, 0, 0, 1, 1), (0, 0, 1, 1), (1, 1))


def _ends(x: Tensor, d: int) -> tuple[Tensor, Tensor]:
    n = x.size(d) - 1
    return x.narrow(d, 0, n), x.narrow(d, 1, n)


def _components(fluid: Tensor) -> tuple[Tensor | None, Tensor]:
    """Label contiguous z runs, joining overlapping runs in adjacent rows.

    Only adjacent runs enter the connectivity graph. In most applications
    the exterior is connected and
    each gauge projection then costs just a reduction and a scaled mask.
    """
    mask = fluid.cpu().numpy()
    start = mask.copy()
    start[:, :, 1:] &= ~mask[:, :, :-1]
    runs = start.cumsum(dtype=np.int32).reshape(mask.shape) - 1
    count = int(runs[-1, -1, -1]) + 1
    if not count:
        raise ValueError("Need at least one fluid cell")
    labels = np.arange(count)
    edges = []
    for d in (0, 1):
        m, s, r = (a.swapaxes(0, d) for a in (mask, start, runs))
        link = m[1:] & m[:-1] & (s[1:] | s[:-1])
        edges.append((r[1:][link], r[:-1][link]))
    while True:
        old = labels.copy()
        for i, j in edges:
            a, b = labels[i], labels[j]
            np.minimum.at(labels, a, b)
            np.minimum.at(labels, b, a)
        labels = labels[labels]
        if np.array_equal(labels, old):
            break
    ids, groups = np.unique(labels, return_inverse=True)
    if len(ids) == 1:
        return None, fluid.double() / int(mask.sum())
    groups = groups[runs]
    groups[~mask] = len(ids)  # discard the solid bin in each reduction
    volumes = np.bincount(groups.ravel(), minlength=len(ids) + 1)
    return torch.as_tensor(groups, device=fluid.device), torch.as_tensor(
        volumes.clip(min=1), dtype=torch.float64, device=fluid.device
    ).reciprocal()


def _interpolation(n: int, template: Tensor) -> Tensor:
    x = torch.arange(n, dtype=template.dtype, device=template.device)[:, None] * 0.5 - 0.25
    xc = torch.arange((n + 1) // 2, dtype=template.dtype, device=template.device)
    matrix = (1 - (x - xc).abs()).clamp_min(0)
    return matrix / matrix.sum(1, keepdim=True)


def _transfer(x: Tensor, px: Tensor, py: Tensor, pz: Tensor) -> Tensor:
    """Apply three 1-D operators without materializing a 3-D transfer matrix."""
    x = (px @ x.flatten(1)).view(-1, *x.shape[1:])
    return (py @ x) @ pz.T


class _Level:
    """A symmetric V-cycle with mask-normalized trilinear interpolation."""

    def __init__(self, mask: Tensor, k: MAC3D, multigrid: bool):
        self.k = k
        self.mask = mask
        self.coarse = None
        self.inverse = None
        diagonal = sum(sum(_ends(f, d)) for d, f in enumerate(k))
        self.jacobi = torch.where(diagonal > 0, diagonal.reciprocal(), 0.0)
        if not multigrid:
            return
        if mask.numel() <= 512:
            # Only the preconditioner gets a shift. This regularizes the
            # Neumann nullspaces, including disconnected aggregates.
            peak = diagonal.max()
            shift = torch.where(peak > 0, 1e-6 * peak, 1.0)
            matrix = torch.diag((diagonal + shift).flatten())
            for d, (f, stride) in enumerate(zip(k, diagonal.stride())):
                if stride >= mask.numel() or mask.size(d) == 1:
                    continue
                off = -_ends(f, d)[1].flatten()[:-stride]
                matrix.diagonal(stride).copy_(off)
                matrix.diagonal(-stride).copy_(off)
            inv = torch.linalg.inv_ex(matrix).inverse
            self.inverse = (inv + inv.T) * 0.5
            return
        self.jacobi.mul_(2 / 3)
        self.p = tuple(_interpolation(n, diagonal) for n in mask.shape)
        # A clipped aggregate on an odd edge is padded by solid cells.
        extra = tuple(v for n in reversed(mask.shape) for v in (0, n % 2))
        mx, my, mz = ((n + 1) // 2 for n in mask.shape)
        support = pad(mask, extra).view(mx, 2, my, 2, mz, 2).any((1, 3, 5))
        coarse_k = []
        for d, f in enumerate(k):
            # Average each aggregate's four face conductances, then account
            # for doubling the mesh spacing in -div(alpha grad).
            a = pad(f, extra).movedim(d, 0)[::2]
            n, y, z = a.shape
            avg = a.reshape(n, y // 2, 2, z // 2, 2).sum((2, 4)) * (1 / 16)
            coarse_k.append(avg.movedim(0, d).contiguous())
        self.coarse = _Level(support, tuple(coarse_k), True)
        self.scale = mask / _transfer(support.double(), *self.p).clamp_min(1e-8)
        self.restrict = self.scale / 8

    def action(self, p: Tensor) -> Tensor:
        return -sum((k * pad(p.diff(dim=d), _PADS[d])).diff(dim=d) for d, k in enumerate(self.k))

    def cycle(self, rhs: Tensor) -> Tensor:
        if self.inverse is not None:
            return (self.inverse @ rhs.flatten()).view_as(rhs) * self.mask
        if self.coarse is None:
            return self.jacobi * rhs
        z = self.jacobi * rhs
        r = self.restrict * (rhs - self.action(z))
        px, py, pz = self.p
        correction = self.coarse.cycle(_transfer(r, px.T, py.T, pz.T))
        z = torch.addcmul(z, self.scale, _transfer(correction, *self.p))
        return torch.addcmul(z, self.jacobi, rhs - self.action(z))

    def buffers(self):
        """Coefficient-dependent buffers only. The geometry is fixed."""
        yield from self.k
        if self.inverse is not None:
            yield self.inverse
        else:
            yield self.jacobi
        if self.coarse is not None:
            yield from self.coarse.buffers()


@dataclass(frozen=True, eq=False)
class ProjectionPlan3D:
    """Snapshot for one coefficient trial. Reuse for forward and adjoint solves."""

    _solver: MaskedEllipticSCF3D
    _alpha: Tensor | float | None
    _version: int | None
    _weights: MAC3D
    _level: _Level

    @property
    def level_shapes(self) -> tuple[tuple[int, int, int], ...]:
        level, shapes = self._level, []
        while level is not None:
            shapes.append(tuple(level.mask.shape))
            level = level.coarse
        return tuple(shapes)


class _CudaBlock:
    """Capture a fixed number of PCG steps with private mutable scratch."""

    def __init__(self, solver, level, state):
        stream = torch.cuda.Stream(device=level.mask.device)
        current = torch.cuda.current_stream(level.mask.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self.level = deepcopy(level)
            self.state = tuple(x.clone() for x in state)
            args = self.level, self.state, solver.check_interval
            solver._block(*args)  # warm cuBLAS before capture
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin()
            try:
                self.outputs = solver._block(*args)
            finally:
                self.graph.capture_end()
        current.wait_stream(stream)
        self.loaded = level

    def load(self, level):
        if level is not self.loaded:
            for dst, src in zip(self.level.buffers(), level.buffers(), strict=True):
                dst.copy_(src)
            self.loaded = level

    def run(self, state):
        for dst, src in zip(self.state, state):
            dst.copy_(src)
        self.graph.replay()
        return self.outputs


class MaskedEllipticSCF3D:
    """Solve -D alpha G p = -D f and return (f - alpha G p, p).

    Use full unbatched MAC faces (nx+1,ny,nz), (nx,ny+1,nz), (nx,ny,nz+1).
    The two x end planes of the first argument carry prescribed boundary
    fluxes. The pressure impulse is zero-mean on each connected component.
    Work in float64 internally, returning the dtype of the input velocity.
    """

    def __init__(
        self,
        fluid: Tensor,
        spacing: float,
        *,
        preconditioner: str = "multigrid",
        tol: float = 2e-13,
        max_iter: int | None = None,
        check_interval: int = 4,
        cuda_graphs: bool = True,
    ):
        if fluid.ndim != 3 or fluid.dtype != torch.bool or min(fluid.shape) < 1:
            raise ValueError("Expected a nonempty 3-D boolean fluid mask")
        if preconditioner not in ("multigrid", "jacobi"):
            raise ValueError("Expected multigrid or jacobi")
        if not all(math.isfinite(x) and x > 0 for x in (spacing, tol)):
            raise ValueError("Spacing and tolerance must be positive and finite")
        self.max_iter = max_iter if max_iter is not None else max(256, 24 * max(fluid.shape))
        if not all(isinstance(n, int) and n > 0 for n in (self.max_iter, check_interval)):
            raise ValueError("Expected positive integer iteration limits")
        self.fluid = fluid.contiguous().clone()
        self.spacing, self.tol = spacing, tol
        self.preconditioner, self.check_interval = preconditioner, check_interval
        self.cuda_graphs = cuda_graphs and fluid.is_cuda
        self._graphs = {}
        self._labels, self._norm = _components(self.fluid)
        interior = []
        for d in range(3):
            a, b = _ends(self.fluid, d)
            interior.append(pad(a & b, _PADS[d]))
        self._interior = tuple(interior)
        x = interior[0].clone()
        x[0], x[-1] = self.fluid[0], self.fluid[-1]
        self.faces = (x, *interior[1:])
        self.last_iterations = self.last_adjoint_iterations = self.setup_count = 0

    def divergence(self, u: Tensor, v: Tensor, w: Tensor) -> Tensor:
        return (u.diff(dim=0) + v.diff(dim=1) + w.diff(dim=2)) / self.spacing

    def _gradient(self, p: Tensor) -> MAC3D:
        # -D^T also acts on prescribed fluxes in the pullback.
        return tuple(pad(p, sides).diff(dim=d) / self.spacing for d, sides in enumerate(_PADS))

    @torch.no_grad()
    def prepare(self, alpha: Tensor | float | None = None) -> ProjectionPlan3D:
        """Cache harmonic face permeabilities and a geometric hierarchy for this trial."""
        a = torch.as_tensor(
            1.0 if alpha is None else alpha, device=self.fluid.device, dtype=torch.float64
        )
        if a.ndim and a.shape != self.fluid.shape:
            raise ValueError("Expected scalar or cell-wise alpha")
        if alpha is not None and not (torch.isfinite(a) & (a > 0)).all():
            raise ValueError("alpha must be positive and finite")
        if a.ndim:
            resistance = a.reciprocal()
            weights = tuple(
                pad(2 / sum(_ends(resistance, d)), _PADS[d]) * mask
                for d, mask in enumerate(self._interior)
            )
        else:
            weights = tuple(mask * a.double() for mask in self._interior)
        k = tuple(f / self.spacing**2 for f in weights)
        level = _Level(self.fluid, k, self.preconditioner == "multigrid")
        self.setup_count += 1
        version = None
        if isinstance(alpha, Tensor) and not alpha.is_inference():
            version = alpha._version
        return ProjectionPlan3D(self, alpha, version, weights, level)

    def _sum(self, x: Tensor, labels: Tensor) -> Tensor:
        return torch.zeros_like(self._norm).scatter_add_(0, labels.flatten(), x.flatten())

    def _gauge(self, x: Tensor) -> Tensor:
        if self._labels is None:
            return x - self._norm * x.sum()
        means = self._sum(x, self._labels) * self._norm
        return x - means[self._labels]

    def _check_flux(self, x: Tensor):
        left, right = x[0].double(), x[-1].double()
        if self._labels is None:
            error, scale = left.sum() - right.sum(), left.abs().sum() + right.abs().sum()
        else:
            li, ri = self._labels[0], self._labels[-1]
            error = self._sum(left, li) - self._sum(right, ri)
            scale = self._sum(left.abs(), li) + self._sum(right.abs(), ri)
        if (error.abs() > 64 * torch.finfo(x.dtype).eps * scale).any():
            raise ValueError("Unbalanced prescribed x boundary flux in a fluid component")

    def _block(self, level, state, steps):
        """Run PCG recurrences on device, freezing the first converged iterate."""
        p, r, d, rz, target = state
        active = r.abs().amax() > target
        flags = []
        for _ in range(steps):
            flags.append(active)
            ad = level.action(d)
            step = torch.where(active, rz, 0.0) / torch.where(active, (d * ad).sum(), 1.0)
            p = torch.addcmul(p, step, d)
            r = self._gauge(torch.addcmul(r, -step, ad))
            active = active & (r.abs().amax() > target)
            z = level.cycle(r)
            new_rz = (r * z).sum()
            beta = torch.where(active, new_rz, 0.0) / torch.where(active, rz, 1.0)
            d = torch.addcmul(z, beta, d)
            rz = new_rz
        return (p, r, d, rz, target), torch.stack(flags).sum(), active

    def _pcg(self, rhs: Tensor, level: _Level, guess=None, *, adjoint=False):
        p = torch.zeros_like(rhs)
        r = rhs * self.fluid
        if guess is not None:
            p = self._gauge(guess.to(rhs) * self.fluid)
            r = r - level.action(p)
        r = self._gauge(r)
        scale = r.abs().amax()
        # Pressure cotangents can be spatially constant, in which case
        # a tiny residual after removing the gauge is just roundoff.
        target = rhs.abs().amax() * 2e-13 if adjoint else self.tol + 1e-15 * scale
        if scale <= target:
            return p, 0
        d = level.cycle(r)
        state = p, r, d, (d * r).sum(), target
        block = None
        if self.cuda_graphs and self.max_iter >= self.check_interval:
            key = torch.cuda.current_stream(rhs.device).cuda_stream
            try:
                if key not in self._graphs:
                    self._graphs[key] = _CudaBlock(self, level, state)
                block = self._graphs[key]
                block.load(level)
            except RuntimeError as exc:
                warnings.warn(
                    f"Falling back to eager PCG after CUDA capture error: {exc}", stacklevel=2
                )
                self.cuda_graphs = False
                block = None
        for start in range(0, self.max_iter, self.check_interval):
            n = min(self.check_interval, self.max_iter - start)
            if block is not None and n == self.check_interval:
                state, count, active = block.run(state)
            else:
                state, count, active = self._block(level, state, n)
            if not active:
                p, r = state[:2]
                if not r.isfinite().all():
                    raise RuntimeError("Non-finite pressure residual")
                return self._gauge(p), start + int(count)
        raise RuntimeError(f"Pressure PCG failed to converge in {self.max_iter} iterations")

    def project(
        self,
        u: Tensor,
        v: Tensor,
        w: Tensor,
        *,
        alpha: Tensor | float | None = None,
        plan: ProjectionPlan3D | None = None,
        p_init: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project with either fresh alpha or its prepared snapshot.

        p_init is an optional detached pressure impulse warm start. The
        implicit derivative is independent of this iterative solver hint.
        """
        if u.dtype not in (torch.float64, torch.float32):
            raise TypeError("Use float32 or float64 faces")
        for f, mask in zip((u, v, w), self.faces):
            if f.shape != mask.shape or f.device != mask.device or f.dtype != u.dtype:
                raise ValueError("Incompatible MAC shapes, devices or dtypes")
        if p_init is not None and p_init.shape != self.fluid.shape:
            raise ValueError("Expected cell-wise pressure impulse")
        if plan is None:
            plan = self.prepare(alpha)
        elif plan._solver is not self:
            raise ValueError("Projection plan belongs to another solver")
        elif alpha is not None and alpha is not plan._alpha:
            if isinstance(alpha, Tensor) or isinstance(plan._alpha, Tensor) or alpha != plan._alpha:
                raise ValueError("Projection plan belongs to a different alpha")
        source = plan._alpha if isinstance(plan._alpha, Tensor) else None
        if plan._version is not None and source._version != plan._version:
            raise ValueError("alpha changed in place. Prepare a fresh projection plan")
        return _Sternheimer3D.apply(u, v, w, source, plan, p_init)

    __call__ = project


class _Sternheimer3D(torch.autograd.Function):
    """Save the pressure fixed point and trial coefficients only."""

    @staticmethod
    def forward(ctx, u, v, w, alpha, plan, p_init):
        solver = plan._solver
        faces = tuple(f * m for f, m in zip((u, v, w), solver.faces))
        solver._check_flux(faces[0])
        faces = tuple(x.double() for x in faces)
        rhs = -solver.divergence(*faces)
        p, solver.last_iterations = solver._pcg(rhs, plan._level, p_init)

        def correct(values, pressure):
            return tuple(
                x - a * g for x, a, g in zip(values, plan._weights, solver._gradient(pressure))
            )

        out = correct(faces, p)
        # Cancellation when differencing large pressure impulses may leave
        # a true flux residual exceeding the recursive PCG residual.
        residual = -solver.divergence(*out)
        if residual.abs().amax() > 4 * solver.tol:
            dp, extra = solver._pcg(residual, plan._level)
            out = correct(out, dp)
            solver.last_iterations += extra
            p = p + dp
        ctx.plan = plan
        ctx.save_for_backward(p, alpha)
        return tuple(x.to(u) for x in (*out, p))

    @staticmethod
    @once_differentiable
    def backward(ctx, du, dv, dw, q):
        p, alpha = ctx.saved_tensors
        plan = ctx.plan
        solver = plan._solver
        # A lambda = q + D(alpha h), including any pressure cotangent q.
        h = du, dv, dw
        rhs = q.double() + solver.divergence(*(a * x for a, x in zip(plan._weights, h)))
        lam, solver.last_adjoint_iterations = solver._pcg(rhs, plan._level, adjoint=True)
        df = tuple((x + g) * mask for x, g, mask in zip(h, solver._gradient(lam), solver.faces))
        da = None
        if ctx.needs_input_grad[3]:
            # Harmonic mean derivative on either adjacent cell i is
            # d alpha_face / d alpha_i = alpha_face^2 / (2 alpha_i^2).
            face_grad = (
                -x * g * a.square() for x, g, a in zip(df, solver._gradient(p), plan._weights)
            )
            cell_grad = sum(sum(_ends(f, d)) for d, f in enumerate(face_grad))
            da = (cell_grad * 0.5 / alpha.to(p).square()).sum_to_size(alpha.shape).to(alpha)
        return (*(x.to(du) for x in df), da, None, None)
