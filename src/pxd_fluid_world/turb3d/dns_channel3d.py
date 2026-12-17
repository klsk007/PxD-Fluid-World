"""Staggered, pressure-driven channel DNS in friction units (delta = u_tau,target = 1).

Velocity layout: (..., 3, nx, ny, nz). The streamwise and spanwise
components live at cell centers, v on the upper face of each cell. The
bottom v trace is implicit. Both tangential wall traces are prescribed
Dirichlet data, not unknowns at the first and last cell centers.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from ._mkm import PROFILES


def _operators(faces):
    """Construct 1D FV operators once, in double precision.

    D and G are minus adjoints in the cell and interior-face volume norms.
    A shared *viscous* flux uses a curvature correction from adjacent
    parabolas because the midpoint between centers differs from the face.
    Thus even the wall flux is exact for plane Poiseuille flow.
    """
    y = (faces[1:] + faces[:-1]) / 2
    h = np.diff(faces)
    ny = y.size
    eye = np.eye(ny)
    g = np.diff(eye, axis=0) / np.diff(y)[:, None]
    d = np.diff(np.eye(ny + 1), axis=0)[:, 1:-1] / h[:, None]
    # Rows of B map interior values to wall and interior samples.
    b = np.pad(eye, ((1, 1), (0, 0)))
    x = np.r_[-1.0, y, 1.0]
    slope = np.diff(b, axis=0) / np.diff(x)[:, None]
    curvature = 2 * np.diff(slope, axis=0) / (x[2:] - x[:-2])[:, None]
    corrected = np.pad(curvature, ((1, 1), (0, 0)), mode="edge")
    shift = faces - (x[1:] + x[:-1]) / 2
    flux = slope + shift[:, None] * (corrected[1:] + corrected[:-1]) / 2
    lu = np.diff(flux, axis=0) / h[:, None]
    lv = np.pad(g @ d, ((0, 1), (0, 1)))
    return d, g, np.stack([lu, lv, lu]), flux[0]


def _profile(y_plus, mean, urms, vrms, wrms, shear, re_tau, bulk, u_tau):
    peak = int(np.argmax(urms))
    return dict(
        y_plus=y_plus.tolist(),
        u_plus=mean.tolist(),
        u_rms=urms.tolist(),
        v_rms=vrms.tolist(),
        w_rms=wrms.tolist(),
        minus_uv=shear.tolist(),
        re_tau=float(re_tau),
        u_tau=float(u_tau),
        bulk=float(bulk),
        cf=float(2 * (u_tau / bulk) ** 2),
        peak_y_plus=float(y_plus[peak]),
        peak_u_rms=float(urms[peak]),
    )


def mkm_reference():
    """MKM 1999 nominal Re_tau=180 run. The archived measured value is 178.12."""
    y, u, uu, vv, ww, uv = np.array(PROFILES).T
    bulk = np.sum(np.diff(y) * (u[1:] + u[:-1]) / 2) / y[-1]
    return _profile(y, u, np.sqrt(uu), np.sqrt(vv), np.sqrt(ww), -uv, 178.12, bulk, 1.0)


class ChannelDNS:
    """2/3 dealiased Fourier x,z, staggered stretched FV y, CN/AB2 time advance."""

    def __init__(
        self,
        nx=128,
        ny=96,
        nz=128,
        *,
        device="cpu",
        dtype=torch.float64,
        nu=1 / 180,
        dt=0.0003,
        lx=2 * math.pi,
        lz=math.pi,
        stretch=1.6,
    ):
        if min(nx, ny, nz) < 3 or min(nu, dt, lx, lz) <= 0 or stretch < 0:
            raise ValueError("Invalid resolution, spacing or physical parameters")
        self.nx, self.ny, self.nz = nx, ny, nz
        self.device, self.dtype = torch.device(device), dtype
        self.nu, self.dt, self.lx, self.lz, self.stretch = nu, dt, lx, lz, stretch
        self.shape = nx, ny, nz

        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=dtype)

        edges = np.linspace(-1.0, 1.0, ny + 1)
        if stretch:
            edges = np.tanh(stretch * edges) / np.tanh(stretch)
        h = np.diff(edges)
        self.faces = tensor(edges)
        self.y = tensor((edges[1:] + edges[:-1]) / 2)
        self.h = tensor(h[:, None])
        self.dy = tensor(np.diff((edges[1:] + edges[:-1]) / 2)[:, None])
        self.force = tensor([1, 0, 0]).view(3, 1, 1, 1)
        d, g, lap, tau = _operators(edges)
        self.wall_gradient = tensor(tau)
        self.ly = tensor(lap)
        self.cn_inv = tensor(np.linalg.inv(np.eye(ny) - (0.5 * nu * dt) * lap))
        ix = np.fft.fftfreq(nx, 1 / nx)[:, None, None]
        iz = np.fft.rfftfreq(nz, 1 / nz)[None, None, :]
        self.keep = tensor((3 * abs(ix) < nx) & (3 * iz < nz))
        self.k_sq = tensor((ix * (2 * math.pi / lx)) ** 2 + (iz * (2 * math.pi / lz)) ** 2)
        # Odd derivatives vanish on Nyquist planes of real-valued grids.
        kx = np.where(abs(ix) == nx / 2, 0, ix * (2 * math.pi / lx))
        kz = np.where(iz == nz / 2, 0, iz * (2 * math.pi / lz))
        self.dx, self.dz = 1j * tensor(kx), 1j * tensor(kz)
        # Batched tridiagonal Neumann solve by fast diagonalization. All
        # horizontal modes share the same eigenvectors of -DG. Symmetrize
        # with cell volumes so that the inverse uses a transpose.
        sym = np.sqrt(h[:, None] / h[None, :]) * (-d @ g)
        eig, vec = np.linalg.eigh(sym)
        eig[0] = 0.0
        self.analysis = tensor(vec.T * np.sqrt(h))
        self.synthesis = tensor(vec / np.sqrt(h[:, None]))
        k2 = kx**2 + kz**2
        self.nonzero = tensor(k2 != 0)
        self.green = tensor(1 / (eig[:, None] + np.where(k2 == 0, np.inf, k2)))

    def fft(self, u):
        return torch.fft.rfftn(u, dim=(-3, -1), norm="forward")

    def ifft(self, q):
        return torch.fft.irfftn(q, s=(self.nx, self.nz), dim=(-3, -1), norm="forward")

    @staticmethod
    def _dy_matrix(m, a):
        # A single GEMM per field or component, shared across the x,z planes.
        # Transform both real/imag parts using the same real matrix.
        if a.is_complex():
            v = torch.view_as_real(a).flatten(-2)
            b = (m @ v.transpose(-3, -2).flatten(-2)).reshape_as(v.transpose(-3, -2))
            return torch.view_as_complex(b.transpose(-3, -2).unflatten(-1, (-1, 2)))
        v = a.transpose(-3, -2)
        return (m @ v.flatten(-2)).reshape_as(v).transpose(-3, -2)

    def _div_hat(self, u, v, w):
        return self.dx * u + self.dz * w + F.pad(v, (0, 0, 1, 0)).diff(dim=-2) / self.h

    def divergence(self, u):
        return self.ifft(self._div_hat(*self.fft(u).unbind(-4)))

    def project_hat(self, q):
        """Orthogonal projection in the FV norms. Zero modes have v=0 identically."""
        a, v, w = q.unbind(-4)
        v = F.pad(v[..., :-1, :], (0, 0, 0, 1))
        rhs = self._div_hat(a, v, w)
        p = self._dy_matrix(self.synthesis, self.green * self._dy_matrix(self.analysis, rhs))
        gy = F.pad(p.diff(dim=-2) / self.dy, (0, 0, 0, 1))
        return torch.stack([a + self.dx * p, (v + gy) * self.nonzero, w + self.dz * p], -4)

    def project(self, u):
        return self.ifft(self.project_hat(self.fft(u)))

    @staticmethod
    def wall_traces(u):
        """Dirichlet traces at y=-1,+1 in the staggered representation."""
        a, v, w = u.unbind(-4)
        upper = torch.stack(
            [torch.zeros_like(a[..., -1, :]), v[..., -1, :], torch.zeros_like(w[..., -1, :])], -3
        )
        return torch.zeros_like(upper), upper

    def _transport(self, u, viscosity):
        # Momentum fluxes on staggered dual cells. Interpolate mass flux
        # with volume weights, transported momentum with centered averages.
        a, v, w = u.unbind(-4)
        ac = a * self.h
        wc = w * self.h
        af = F.pad((ac[..., :-1, :] + ac[..., 1:, :]) * 0.5 / self.dy, (0, 0, 0, 1))
        wf = F.pad((wc[..., :-1, :] + wc[..., 1:, :]) * 0.5 / self.dy, (0, 0, 0, 1))
        xx, xv, xz, zv, zz = self.fft(
            torch.stack([a * a, af * v, a * w, wf * v, w * w], -4)
        ).unbind(-4)
        flux = self.dx * torch.stack((xx, xv, xz), -4) + self.dz * torch.stack((xz, zv, zz), -4)
        if viscosity:
            flux = flux + self.nu * self.k_sq * self.fft(u)

        def transport_y(q):
            f = 0.5 * v[..., :-1, :] * (q[..., 1:, :] + q[..., :-1, :])
            return F.pad(f, (0, 0, 1, 1)).diff(dim=-2) / self.h

        vc = 0.5 * (v + F.pad(v[..., :-1, :], (0, 0, 1, 0)))
        dv = F.pad(vc.square().diff(dim=-2) / self.dy, (0, 0, 0, 1))
        return -self.ifft(flux) - torch.stack((transport_y(a), dv, transport_y(w)), -4)

    def advection(self, u):
        """Negative conservative momentum convection, before pressure and truncation."""
        return self._transport(u, False)

    def diffusion(self, u):
        """Velocity Laplacian, without viscosity."""
        return self._dy_matrix(self.ly, u) - self.ifft(self.k_sq * self.fft(u))

    def cn(self, u, rhs):
        """Solve (I-aL_y)u*=(I+aL_y)u + dt*rhs, a=nu*dt/2."""
        return self._dy_matrix(self.cn_inv, 2 * u + self.dt * rhs) - u

    def step(self, u, prev=None):
        """Return the next velocity and AB2 history. Initialize history with None."""
        f = self._transport(u, True)
        rhs = f if prev is None else 1.5 * f - 0.5 * prev
        trial = self.cn(u, rhs + self.force)
        return self.ifft(self.project_hat(self.fft(trial) * self.keep)), f

    def poiseuille(self):
        profile = (1 - self.y.square()) / (2 * self.nu)
        return (self.force * profile[:, None]).expand(3, *self.shape).contiguous()

    def turbulent(self, seed=17):
        """Initial condition only. Project anisotropic random streaks and rolls.

        The MKM envelope is used only here. Neither the time integrator nor
        the statistics routines nudge DNS states toward these data.
        """
        gen = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn(3, *self.shape, device=self.device, dtype=self.dtype, generator=gen)
        kx, kz = self.dx.imag, self.dz.imag
        filt = self.keep * (self.k_sq > 0) * (1 - torch.exp(-0.05 * kz.square()))
        filt *= torch.exp(-0.5 * ((kx / 5) ** 2 + (kz / 19) ** 2))
        colored = self.ifft(self.fft(noise) * filt)
        kernel = torch.exp(-0.5 * ((self.y[:, None] - self.y) / 0.075) ** 2)
        colored = self._dy_matrix(kernel, colored)
        a, b, c = (colored / colored.std(dim=(-3, -1), keepdim=True)).unbind(0)
        ref = mkm_reference()
        d = ((1 - self.y.abs()) / self.nu).cpu().numpy()

        def amp(name):
            values = np.interp(d, ref["y_plus"], ref[name])
            return torch.as_tensor(values, device=self.device, dtype=self.dtype)[:, None]

        streak = amp("u_plus") + amp("u_rms") * a
        roll = 1.45 * amp("v_rms") * (0.8 * b + 0.6 * self.y.sign()[:, None] * a)
        v = F.pad(0.5 * (roll[:, :-1] + roll[:, 1:]), (0, 0, 0, 1))
        w = 1.3 * amp("w_rms") * c
        # One residual correction on the random, initially compressible seed
        # removes amplification of round-off by the smallest wall spacing.
        seed_hat = self.project_hat(self.fft(torch.stack([streak, v, w])))
        return self.ifft(self.project_hat(seed_hat))


def compute_channel_statistics(u, solver):
    """Pool samples and x,z planes, fold the two walls with odd v symmetry.

    The measured u_tau comes from a quadratic one-sided wall gradient,
    not the imposed pressure gradient. Velocity units are based on this
    measured value. The integration for U_bulk uses the FV cell volumes.
    """
    a, v, w = u.reshape(-1, 3, *solver.shape).unbind(1)
    v = (v + F.pad(v[..., :-1, :], (0, 0, 1, 0))) / 2
    dims = (0, 1, 3)
    mean = a.mean(dims)
    du = a - mean[:, None]
    dv = v - v.mean(dims)[:, None]
    dw = w - w.mean(dims)[:, None]

    def fold(x, parity=1):
        return ((x + parity * x.flip(0)) * 0.5)[: (solver.ny + 1) // 2]

    tau = solver.nu * torch.dot(solver.wall_gradient, (mean + mean.flip(0)) * 0.5)
    utau = tau.sqrt()
    re = utau / solver.nu
    bulk = torch.dot(mean, solver.h[:, 0]) / 2
    y = (1 + solver.y[: (solver.ny + 1) // 2]) * re
    rms = [fold(q.square().mean(dims)).sqrt() / utau for q in (du, dv, dw)]
    shear = -fold((du * dv).mean(dims), -1) / tau
    arr = torch.stack([y, fold(mean) / utau, *rms, shear]).detach().cpu().numpy()
    return _profile(*arr, *torch.stack([re, bulk, utau]).detach().cpu().numpy())
