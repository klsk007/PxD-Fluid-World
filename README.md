# PxD-Fluid-World 0.9.0

[L40 measurements](benchmarks/v090_gpu_benchmark.json) · [Upgrade specification](V090_UPGRADE_SPEC.md) · [3D solvers and models](src/pxd_fluid_world/turb3d) · [v0.8 results](V080_RESULTS.md)

**PxD-3D-Geom-LWM ran 22.36–26.06× faster than the million-cell DNS on four held-out obstacles.** All four 40-step forecasts passed the 20× speed target and the 10⁻¹¹ divergence limit. The largest absolute divergence across all latent states and terminal decodes was 1.76 × 10⁻¹³. Solid speeds and blocked-face fluxes were zero on the represented masks.

**The models made different trade-offs.** PxD had lower wake velocity and vorticity errors on every geometry. Its hardest case was the torus, with 13.85% wake velocity NRMSE. The unconstrained model ran faster and matched total kinetic energy more closely on all four cases, despite large latent divergence and flow into coarse solids. Neither model reproduced sphere drag well. Even the numerical reference exceeded the experimental correlation by 37.13%.

Cached multigrid accelerated the largest pressure solves by 2.48–6.89× over cold Jacobi PCG. In a separate non-twin inversion, 2,018 noisy velocity probes recovered a hidden sphere with **0.9147 volumetric IoU** across 32,768 unknowns.

## Zero-shot forecasts on 1,179,648 cells

The duct measures 4/3 × 1 × 1 with inlet speed 1 and kinematic viscosity 0.0014. The reference and both forecasts start from the same sharp-wall flow after 60 spin-up steps. DNS advances 240 more steps of Δt = 0.008/6. Each model encodes once, advances **40 uninterrupted latent steps** of Δt = 0.008 and decodes once. A separate replay checks the initial and all 40 subsequent latent states. Its terminal tensors matched the timed forecasts exactly in all eight runs. The decoded column is the single terminal field.

| Obstacle | Model | Peak latent divergence | Decoded divergence | Both < 10⁻¹¹ | Peak solid speed | Peak blocked-face speed | Speedup | ≥ 20× |
|---|---|---:|---:|:---:|---:|---:|---:|:---:|
| Sphere | PxD | 1.644e-13 | 6.994e-14 | **PASS** | 0 | 0 | 22.46× | **PASS** |
| Sphere | Unconstrained | 29.51 | 7.394e-14 | **FAIL** | 0.3121 | 0.6071 | 99.32× | **PASS** |
| Curved elbow | PxD | 1.148e-13 | 6.362e-14 | **PASS** | 0 | 0 | 22.36× | **PASS** |
| Curved elbow | Unconstrained | 86.95 | 6.894e-14 | **FAIL** | 0.50903 | 0.77556 | 97.78× | **PASS** |
| Torus | PxD | 1.642e-13 | 6.695e-14 | **PASS** | 0 | 0 | 26.06× | **PASS** |
| Torus | Unconstrained | 242.7 | 9.059e-14 | **FAIL** | 0.56734 | 0.79901 | 110.80× | **PASS** |
| Staggered pair | PxD | 1.757e-13 | 6.628e-14 | **PASS** | 0 | 0 | 22.36× | **PASS** |
| Staggered pair | Unconstrained | 33.94 | 6.811e-14 | **FAIL** | 0.58733 | 1.0693 | 99.24× | **PASS** |

Solid speed is the maximum cell-centered magnitude within the coarse solid. The blocked-face column measures the largest absolute normal velocity on a closed coarse face. Both maxima span the latent trajectory. Both arms have zero penetration after the common fine decoder. Peak divergence is the largest absolute MAC divergence in duct units. The specification sets numerical cutoffs for divergence and speed. The penetration and accuracy comparisons have no specified cutoffs.

| Obstacle | Model | Wake velocity NRMSE | Wake curl RMSE | DNS energy | Model energy | Relative energy error |
|---|---|---:|---:|---:|---:|---:|
| Sphere | PxD | 4.078% | 0.6309 | 0.541487 | 0.530402 | 2.047% |
| Sphere | Unconstrained | 8.660% | 2.3519 | 0.541487 | 0.537259 | 0.781% |
| Curved elbow | PxD | 9.439% | 1.5122 | 0.556963 | 0.542635 | 2.573% |
| Curved elbow | Unconstrained | 20.291% | 4.0950 | 0.556963 | 0.546737 | 1.836% |
| Torus | PxD | 13.847% | 2.2706 | 0.592125 | 0.571815 | 3.430% |
| Torus | Unconstrained | 38.573% | 9.3428 | 0.592125 | 0.577795 | 2.420% |
| Staggered pair | PxD | 3.885% | 0.6256 | 0.541773 | 0.530634 | 2.056% |
| Staggered pair | Unconstrained | 10.346% | 3.1897 | 0.541773 | 0.538111 | 0.676% |

The wake begins after the last occupied x plane and spans the central two thirds in y and z. Velocity NRMSE is the L₂ error divided by the DNS L₂ norm on that region. Curl RMSE uses all three components in units of U/H. Energy is ½⟨|u|²⟩ over the entire fluid, in U². H and U are the unit duct height and inlet speed. All accuracy metrics use the terminal snapshot.

![Terminal speed, signed vorticity and constraint checks on four unseen geometries](outputs/v090_3d_ood_geometries_rollout.png)

**Held-out wakes.** Panels (a) sphere, (b) curved elbow, (c) torus and (d) staggered pair compare DNS, PxD and the unconstrained model from left to right. Upper slices show speed in x–y at z index 48. Lower slices show signed ωᵧ in x–z at y index 48, with red positive and blue negative. Flow runs to the right. Curves outline the solid. The transverse crop retains the central two thirds. Display limits of 2U and ±24 U/H affect only the colors. Panel (e) compares wake error, peak solid speed and peak divergence across latents and the final decode.

### Sphere drag and through-flow

At Re = UD/ν = 200, the [Clift–Grace–Weber correlation, Eq. 24.7](https://www.sandia.gov/app/uploads/sites/315/2025/11/Fuego_Verification_5_18.pdf#page=196) gives C<sub>D</sub> = 24(1 + 0.1935 Re<sup>0.6305</sup>)/Re = **0.77563**. The final DNS estimate is **1.06359**, an absolute relative discrepancy of **37.13%**. Surface traction sums exposed-face pressure and a half-cell viscous shear approximation. This is a transient, stair-stepped sphere in a confined duct. The free-stream drag law supplies no spatial wake field.

The networks forecast velocities. To estimate drag from those velocities, one separate Euler step reconstructs pressure and shear identically for all terminal states. This diagnostic yields C<sub>D</sub> = 1.06355 for DNS, 2.15196 for PxD and 2.18721 for the baseline. It is outside the timed forecast. The sphere wake errors above use the numerical DNS field.

The streamwise volume flux through the torus bore at the ring center is 0.05123 for DNS, 0.05728 for PxD and 0.07578 for the baseline, in units of UH². The bore radius is 0.115H and the total inlet flux is 1.

## L40 timings and pressure scaling

| Obstacle | Model | DNS (s) | Encode (s) | Latent (s) | Decode (s) | Total (s) | Setup (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Sphere | PxD | 10.11411 | 0.009073 | 0.376382 | 0.064791 | 0.450246 | 0.01694 |
| Sphere | Unconstrained | 10.11411 | 0.000675 | 0.036115 | 0.065044 | 0.101834 | 0.01607 |
| Curved elbow | PxD | 10.11278 | 0.009749 | 0.377464 | 0.065104 | 0.452317 | 0.01645 |
| Curved elbow | Unconstrained | 10.11278 | 0.000731 | 0.037907 | 0.064791 | 0.103429 | 0.01712 |
| Torus | PxD | 11.65050 | 0.009080 | 0.372811 | 0.065234 | 0.447125 | 0.01802 |
| Torus | Unconstrained | 11.65050 | 0.000730 | 0.039355 | 0.065064 | 0.105149 | 0.01832 |
| Staggered pair | PxD | 10.11925 | 0.009374 | 0.378201 | 0.065016 | 0.452592 | 0.01713 |
| Staggered pair | Unconstrained | 10.11925 | 0.000880 | 0.035468 | 0.065621 | 0.101968 | 0.01716 |

Speedup divides synchronized DNS time by encode + all latent steps + decode. Setup is the model’s static geometry preparation. Setup, spin-up, kernel warm-up, training and diagnostics are excluded. Each row is one warm forecast without a repeated-trial confidence interval.

| Grid | Mask | α ratio | Jacobi iters | MG iters | Jacobi ms | MG ms | J/MG | Peak divergence J / MG | Both < 10⁻¹¹ |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 32³ | Torus | 1∶1 | 222 | 23 | 27.441 | 9.081 | 3.02× | 1.15e-12 / 5.40e-13 | **PASS** |
| 32³ | Torus | 100∶1 | 227 | 40 | 27.870 | 13.968 | 2.00× | 1.71e-12 / 1.15e-12 | **PASS** |
| 32³ | Curved elbow | 1∶1 | 331 | 23 | 40.592 | 8.900 | 4.56× | 1.37e-12 / 5.97e-13 | **PASS** |
| 32³ | Curved elbow | 100∶1 | 338 | 41 | 41.003 | 15.032 | 2.73× | 1.71e-12 / 8.83e-13 | **PASS** |
| 64³ | Torus | 1∶1 | 458 | 25 | 63.643 | 16.875 | 3.77× | 8.79e-13 / 2.16e-12 | **PASS** |
| 64³ | Torus | 100∶1 | 463 | 56 | 64.168 | 35.427 | 1.81× | 8.71e-13 / 9.57e-13 | **PASS** |
| 64³ | Curved elbow | 1∶1 | 685 | 25 | 95.080 | 16.906 | 5.62× | 9.19e-13 / 1.73e-12 | **PASS** |
| 64³ | Curved elbow | 100∶1 | 695 | 58 | 96.590 | 33.666 | 2.87× | 9.95e-13 / 2.64e-12 | **PASS** |
| 128 × 96² | Torus | 1∶1 | 792 | 27 | 305.657 | 64.341 | 4.75× | 9.65e-13 / 5.66e-13 | **PASS** |
| 128 × 96² | Torus | 100∶1 | 792 | 60 | 305.751 | 123.153 | 2.48× | 9.25e-13 / 7.73e-13 | **PASS** |
| 128 × 96² | Curved elbow | 1∶1 | 1159 | 27 | 443.602 | 64.352 | 6.89× | 8.05e-13 / 4.16e-13 | **PASS** |
| 128 × 96² | Curved elbow | 100∶1 | 1169 | 60 | 448.044 | 123.177 | 3.64× | 9.34e-13 / 9.32e-13 | **PASS** |

Both arms use zero initial pressure and the same plug velocity. Each wall time averages three synchronized solves after warm-up. Cold Jacobi PCG rebuilds its weights each time. Multigrid PCG reuses a prepared plan. The 100∶1 case places α = 0.01 within two cell widths of the surface and 1 elsewhere.

![Pressure iterations and solve time with synchronized L40 forecast breakdown](outputs/v090_3d_multigrid_and_speedup.png)

**Solver and forecast costs.** Panels (a) and (b) compare iteration counts and milliseconds on log axes. Orange circles denote cold Jacobi and teal diamonds cached multigrid. J/MG is their wall-time ratio. Panel (c) shows PxD in teal and the unconstrained model in orange against the dashed 20× target. Panel (d) lists synchronized times in seconds.

### Sternheimer check on a 32³ torus

The test differentiates a random linear functional of projected velocity and pressure with respect to five directions. The prescribed inlet and outlet perturbations carry equal net flux. The relative error is |adjoint − FD|/|FD|, with central differences at ±2 × 10⁻⁵.

| Direction | Implicit | Central FD | Relative error | < 10⁻⁶ |
|---|---:|---:|---:|:---:|
| u | 203.9854537 | 203.9854537 | 3.156e-12 | **PASS** |
| v | 137.6652761 | 137.6652761 | 1.602e-11 | **PASS** |
| w | -109.0970469 | -109.0970469 | 8.371e-12 | **PASS** |
| alpha | -66.55001656 | -66.55001656 | 1.022e-10 | **PASS** |
| boundary flux | -4.313476271 | -4.313476265 | 1.312e-09 | **PASS** |

## Non-twin free-form tomography

A 64³ sharp-mask DNS supplies one snapshot after ten steps of 0.002. The acquisition averages 2³ blocks onto the 32³ reconstruction grid and labels cells with at least 50% solid coverage as solid. A jittered, subsampled lattice retains **2,018 fluid probes** (6.16% of coarse cells), with independent Gaussian velocity noise of standard deviation 0.003U. Selecting fluid sites uses the reference mask, so the sampling pattern itself can carry information about the obstacle.

| Quantity | Measurement |
|---|---:|
| Volumetric IoU | 0.914692 |
| Dice | 0.955446 |
| Wake velocity RMSE, x ≥ 0.625 | 0.017184 U |
| Probe MSE, initial → final | 2.5446e-03 → 1.3947e-04 U² |
| Acquisition / fit / FD check | 1.606 / 7.155 / 0.607 s |
| Subset gradient error < 10⁻⁶ | 1.521e-08 **PASS** |

The [inversion](src/pxd_fluid_world/turb3d/_tomography3d.py) starts with all 32,768 logits at −4 and an empty thresholded mask. It fits a soft impulsive Darcy response, with α = 1 − 0.99 sigmoid(θ), to the noisy data. The coarse forward map omits the DNS time integration. Adam runs 100 steps with isotropic Charbonnier TV, an occupancy penalty and decreasing gradient smoothing. During optimization, the mask only scores IoU. The fitted mask thresholds occupancy at 0.5. A separate heterogeneous trial checks the full regularized objective at 16 random coordinates using a central step of 10⁻⁴ and relative L₂ error. This single early-time sphere test leaves generalization to other shapes and probe layouts open.

![Recovered obstacle cuts, sparse fluid probes and optimizer history](outputs/v090_3d_32768d_tomography.png)

**Recovering a hidden sphere.** Panels (a–c) show x–y, x–z and y–z crops near the centroid. The reference mask is above the inferred occupancy, with the dashed orange outline marking the reference boundary. Panel (d) projects all probe centers in blue and reference solid centers in orange. Panels (e) and (f) track full-volume IoU and mean squared probe error per velocity component on a log scale, respectively.

## Run record

UniScheduler job **329781** ran on **node01** with one NVIDIA L40, eight CPU slots, Python 3.10.20 and PyTorch 2.5.1+cu121. The job took 129 s from scheduler start to completion. The driver recorded 109.5 s, including trajectory generation (10.5 s) and matched fits (11.8 s PxD, 5.7 s baseline). Each arm had 21,704 trainable parameters. Peak PyTorch tensor allocation was 1.20 GB. The `nvidia-smi` monitor took 32 samples at startup, checkpoints and ten-second intervals. It found 0 competing compute PIDs and 0 failed queries. Brief overlaps between samples cannot be excluded.

## How the model advances a flow

The [geometry library](src/pxd_fluid_world/turb3d/geom3d.py) samples a continuous signed field with negative values in the solid. The same field supplies the fine sharp mask, trilinearly sampled coarse distances, smooth occupancy, normalized gradients and permeability. CSG uses a minimum for unions, so interior distances in overlaps are approximate. A prescribed plug enters and exits along x. Tangential velocity obeys no-slip on lateral walls and obstacles. The sharp MAC reference uses conservative minmod MUSCL fluxes, an Euler start and second-order Adams–Bashforth updates with a warm pressure guess. “DNS” denotes this resolved simulation. No grid convergence study establishes continuum accuracy.

The [latent model](src/pxd_fluid_world/turb3d/geom_latent_world_3d.py) restricts fluxes on coincident faces and encodes local velocity variance. Each coarse cell stores three upper face velocities and nine memory channels. The lower planes come from the boundary conditions. The grid shrinks from 128 × 96 × 96 to 32 × 24 × 24, giving **64× fewer spatial sites** and roughly **16× fewer evolving scalars** before static geometry and solver storage. Each step uses staggered advection, diffusion, implicit Brinkman damping, a learned 3D convolutional closure and a cached pressure projection. The closure sees distance, occupancy, surface normals, inlet speed, viscosity and log duct Reynolds number. Its positive edge viscosities remove energy through squared velocity jumps. This sign constraint applies to the SGS contribution alone.

Both models have the same encoder and decoder architectures. The unconstrained model omits the coarse projection and allows signed SGS viscosity. **Both decoders use a fine sharp-mask projection.** A clean decoded field can therefore hide a leaking or compressible latent trajectory. Zero flux refers to blocked grid faces. A feature smaller than a coarse cell can disappear from the latent mask, and neither representation guarantees exact traction on the continuous surface.

### Training and held-out cases

Eight seeded training trajectories on 64 × 48 × 48 use randomized ellipsoids, tilted finite cylinders, rounded boxes and connected box–sphere unions. Spheres occur only as attached lobes in training. A stand-alone sphere, curved elbow, torus and staggered pair are reserved for evaluation. This tests both geometry and resolution transfer. The four cases cannot establish performance for every obstacle.

Each fit starts from the same weights and uses the same 16-interval trajectories, windows, 96 AdamW updates and horizons of 1, 3, 6 and 10 steps. The learning rate decays from 0.002 to 0.0002. Training combines an interface-weighted terminal velocity loss, curl error in cell units with weight 0.2 and coarse velocity error with weight 0.2. The terminal field alone is decoded. Physical arrays use float64 and neural layers use float32.

### Pressure and derivatives

[MaskedEllipticSCF3D](src/pxd_fluid_world/turb3d/elliptic_scf_3d.py) solves −D α G p = −D u and returns u − α G p, with harmonic face weights. The solver checks boundary compatibility and removes a pressure gauge in each connected fluid component. The geometric V-cycle coarsens the mask and face conductances, normalizes trilinear transfer near the solid, and applies a regularized dense inverse when the grid reaches 512 cells or fewer. The shift affects only the preconditioner. PCG checks convergence in four-iteration blocks and can refine a large true residual. A prepared plan belongs to a particular solver and coefficient trial. Updating the tensor requires a fresh plan. The backward pass solves the transposed fixed-point equation and differentiates the harmonic weights without tracing the PCG iterations.

## Reproduction

Install the package with the dev and figures extras. The following CPU example exercises the interface with randomly initialized weights. Use the saved state dictionary for predictions from the fitted model.

```python
import torch
from pxd_fluid_world.turb3d import Obstacle3DDNS, PxD3DGeomLatentWorldModel, sdf3d

torch.set_num_threads(1)
phi = sdf3d("torus", (32, 24, 24))
dns = Obstacle3DDNS(phi, nu=0.0014)
model = PxD3DGeomLatentWorldModel().eval()
# With the trained checkpoint available, uncomment the next line.
# model.load_state_dict(torch.load("checkpoints/v090_pxd.pt", map_location="cpu", weights_only=True))
with torch.no_grad():
    ctx = model.prepare(phi, inlet=1.0, nu=0.0014)
    z = model.encode(dns.initial(), ctx)
    z = model.rollout_latent(z, dt=0.008, steps=40, context=ctx)
    u, v, w = model.decode(z, ctx)
    print(ctx.fine_solver.divergence(u, v, w).abs().max().item())
```

The [GPU driver](benchmarks/run_v090_gpu_bench.py) needs the package source under `src/`, the [launcher](benchmarks/run_gpu_v090.sh) and the [GPU monitor](benchmarks/run_v030_gpu_bench.py) in the run directory. Preserve existing results and checkpoints before repeating. Submit from `hpclogin` with the scheduler environment loaded. The launcher selects `/public/home/xin.chen/apps/mlip-gpu-env/bin/python` on the allocated compute node.

```sh
source /etc/profile
cd /public/home/xin.chen/running/PxD_Fluid_World_v090
jsub -q gpu -gpgpu "1 gmem=45500" -n 8 -J pxd_v090 -o gpu.out -e gpu.err bash benchmarks/run_gpu_v090.sh
```

The gitignored state dictionaries are `checkpoints/v090_pxd.pt` and `checkpoints/v090_baseline.pt`. Generated trajectories stay in memory. The JSON contains the processed inputs for the figures, including terminal slices, probe locations, voxel fields and optimization traces. The [CPU tests](tests/test_v090_geom3d.py) check the numerical operators. The [report audit](tests/test_v090_report.py) independently recomputes the hard decisions, timing ratios and overlap scores. To render all panels at 600 dpi and verify the local checkout, run

```powershell
$py = 'C:/Users/DELL/AppData/Local/Programs/Python/Python312/python.exe'
& $py scripts/render_v090_figures.py
& $py -m pytest -q
& $py -m ruff check src tests scripts benchmarks
```

## Earlier work

[v0.8 calibrated turbulence](V080_RESULTS.md) · [v0.7 3D turbulence](V070_RESULTS.md) · [v0.6 implicit PIMPLE and online prediction](V060_RESULTS.md) · [v0.5 pressure projection and tomography](V050_RESULTS.md) · [v0.4](V040_RESULTS.md) · [v0.3](V030_RESULTS.md) · [v0.2](V020_RESULTS.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.24987-b31b1b.svg)](https://arxiv.org/abs/2612.24987)

Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).
