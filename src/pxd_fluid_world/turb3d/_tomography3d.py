"""Free-form voxel inversion with a soft, impulsive Darcy forward model."""

from dataclasses import dataclass
from math import cos, pi

import torch
from torch import Tensor
from torch.nn import functional as F

from .elliptic_scf_3d import MaskedEllipticSCF3D
from .geom3d import cell_velocity


@dataclass(frozen=True)
class Tomography3DResult:
    logits: Tensor
    alpha: Tensor
    velocity: Tensor
    loss_history: list[float]
    objective_history: list[float]
    iou_history: list[float]

    @property
    def mask(self):
        return self.logits >= 0


def _field(solver, logits, inlet, alpha_min):
    # Impulsive response of an initially uniform stream to porous blockage.
    # Harmonic face transmissivities suppress even a one-sided solid face.
    s = logits.sigmoid()
    a = 1 - (1 - alpha_min) * s
    flux = 2 * a[:-1] * a[1:] / (a[:-1] + a[1:])
    u = inlet * F.pad(flux, (0, 0, 0, 0, 1, 1), value=1)
    v, w = [u.new_zeros(face.shape) for face in solver.faces[1:]]
    projected = solver.project(u, v, w, plan=solver.prepare(a))
    return cell_velocity(*projected[:3]), s, a


def _objective(solver, logits, indices, data, inlet, alpha_min, tv_weight):
    vel, s, a = _field(solver, logits, inlet, alpha_min)
    error = vel.flatten(1)[:, indices].T - data
    mse = error.square().mean()
    # Isotropic Charbonnier TV with zero outward differences at the walls.
    delta = F.pad(s[None, None], (0, 1) * 3, mode="replicate")[0, 0]
    tv = (
        (
            1e-6
            + sum(
                delta.diff(dim=i)[: s.size(0), : s.size(1), : s.size(2)].square() for i in range(3)
            )
        )
        .sqrt()
        .mean()
    )
    penalty = tv_weight * (tv - 1e-3) + 0.002 * s.mean()
    return mse + inlet**2 * penalty, mse, vel, a


def _smooth(gradient, passes):
    g = gradient[None, None]
    for _ in range(passes):
        g = F.avg_pool3d(g, 3, 1, 1, count_include_pad=False)
    return g[0, 0]


def invert_freeform_3d_obstacle(
    shape: tuple[int, int, int],
    probes: Tensor,
    observations: Tensor,
    *,
    inlet: float = 1.0,
    alpha_min: float = 0.01,
    tv_weight: float = 0.025,
    iterations: int = 100,
    lr: float = 0.45,
    true_mask: Tensor | None = None,
) -> Tomography3DResult:
    """Infer one unconstrained logit per voxel from a single noisy snapshot.

    probes contains integer (x, y, z) cell indices, observations contains the
    corresponding three velocities. The optional reference only scores IoU.
    The unknown domain is entirely fluid at initialization. No mask, support,
    shape parameters or reference velocities enter the fit.
    """
    data = observations.detach().double()
    if len(shape) != 3 or min(shape) < 3 or iterations < 1 or inlet <= 0:
        raise ValueError("expected a 3D grid, positive inlet and at least one update")
    if not (0 < alpha_min < 1 and tv_weight >= 0 and lr > 0):
        raise ValueError("invalid permeability, TV weight or learning rate")
    if data.ndim != 2 or data.shape != probes.shape or data.size(-1) != 3 or not len(data):
        raise ValueError("probes and observations must both be nonempty (n, 3) tensors")
    if true_mask is not None and true_mask.shape != shape:
        raise ValueError("reference mask must match the inversion grid")
    loc = probes.to(data.device)
    if (
        loc.dtype not in (torch.int32, torch.int64)
        or (loc < 0).any()
        or (loc >= loc.new_tensor(shape)).any()
        or not data.isfinite().all()
    ):
        raise ValueError("invalid probe indices or nonfinite measurements")
    ids = (loc[:, 0] * shape[1] + loc[:, 1]) * shape[2] + loc[:, 2]
    logits = data.new_full(shape, -4.0, requires_grad=True)
    solver = MaskedEllipticSCF3D(torch.ones_like(logits, dtype=torch.bool), 1 / shape[1])
    opt = torch.optim.Adam([logits], lr=lr, betas=(0.9, 0.99), eps=1e-11)
    losses, objectives, ious = [], [], []
    for step in range(iterations + 1):
        opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < iterations):
            objective, loss, vel, a = _objective(
                solver, logits, ids, data, inlet, alpha_min, tv_weight
            )
        losses.append(loss.detach())
        objectives.append(objective.detach())
        if true_mask is not None:
            ref = true_mask.to(device=data.device, dtype=torch.bool)
            pred = logits.detach() >= 0
            intersection = (ref & pred).sum().double()
            union = (ref | pred).sum()
            ious.append(torch.where(union > 0, intersection / union, 1.0))
        if step == iterations:
            break
        (g,) = torch.autograd.grad(objective, logits)
        progress = step / iterations
        logits.grad = _smooth(g, round(5 * (1 - progress) ** 2))
        opt.param_groups[0]["lr"] = lr * (0.55 + 0.45 * cos(pi * progress))
        opt.step()
    return Tomography3DResult(
        logits.detach(),
        a,
        vel,
        torch.stack(losses).tolist(),
        torch.stack(objectives).tolist(),
        torch.stack(ious).tolist() if ious else [],
    )
