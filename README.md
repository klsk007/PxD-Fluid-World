# PxD-Fluid-World 0.4.0

How much of an obstacle can sparse velocity measurements reveal when the forward simulator and inverse model disagree? These three experiments use a sharp, impermeable Navier–Stokes simulation for measurements and a differentiable porous model for inversion.

- **Tomography.** With 24 probes and 4,096 unknowns, the staggered pair reached IoU 0.957–0.969. The L-shape reached 0.749–0.756.
- **Downstream sensing.** Continuation reduced velocity RMSE and runtime for both shape models. Single-shot gave better overlap. All four inlet speeds were within 1.3%, but viscosity errors remained 65–71%.
- **Neural inversion.** Across four held-out geometries, PxD took 41.19 s versus 90.03 s for the fine PDE adjoint (2.19×). Mean IoU was 0.648 for PxD, 0.731 for the PDE adjoint and 0.569 for No SCF.

[GPU report and figure data](benchmarks/v040_gpu_benchmark.json) · [Strict wake replay](benchmarks/v040_wake_audit.json) · [v0.3.0 results](V030_RESULTS.md) · [v0.2.0 results](V020_RESULTS.md) · [CPU reference](benchmarks/fluid_world_benchmark.json)

## Measurement and scoring

All cases use a unit square, unit density, uniform inflow, no-slip side walls and a pressure outlet. `NS2DOracle` starts from the projection of imposed boundary flux on a fine binary mask and projects both stages of each RK2 step. The inverse starts from plug flow in a clear tube. It applies implicit Brinkman drag and variable-coefficient pressure projection, or a trained V4 step. The fine and coarse solvers share MAC operators, pressure-solver infrastructure and the upwind stencil for the PDE cases. The boundary model and time integration differ even for the 128² PDE comparison.

- **Data.** [PhysicalProbeSpec](src/pxd_fluid_world/inverse_sensors.py) interpolates each staggered velocity component bilinearly at the same physical sites on either grid. Noise is independent Gaussian noise per time, site and component. Only these velocity series enter the objective. Reference fields are restricted after sampling by averaging the fine fluxes crossing each coarse face.
- **Geometry.** The mask threshold is α < 0.5. All scores use the same 64² cells with at least 50% solid coverage counted as solid. IoU measures intersection over union. Dice is twice the overlap divided by the sum of the two areas. Chamfer averages the two directed mean Euclidean distances between four-neighbor boundaries in coarse cells.
- **Wake.** GPU RMSE covers every snapshot and all y at x ≥ 0.55 on the 64² grid. Velocity combines both cell-centered components. Vorticity is ∂v/∂x − ∂u/∂y computed after restriction. This strip includes some trailing body cells for the L and pair. The **strict wake** columns use x ≥ 0.625, downstream of every true body, from a separate CPU replay of the saved GPU estimates. Both strips include the wall layers.
- **Timing.** Synchronized inversion times include optimizer setup, all trials and the final forward evaluation. They exclude observation generation, training and scoring. Peak divergence is the maximum absolute native MAC divergence across all trials, frames and substeps. Times are single measurements.

## 1 · Non-twin tomography with 24 probes

[Tomography protocol](benchmarks/inverse_v040.py) uses four snapshots. Sharp 256² truth takes 16 RK2 steps at Δt = 0.15/256. The 64² inverse takes four first-order steps at Δt = 0.15/64 with known U = 1 and μ = 0.0013. The same 24 sites are outside both bodies and include near-body measurements. All 4,096 logits start at 4 (α ≈ 0.982). The fit uses no shape template or support mask.

Each fit uses 100 Adam updates, velocity MSE and generic spatial regularization. Mean smoothed TV has weight 0.08, mean solid fraction 0.007 and the binarity penalty ramps to 0.14 over the second half. A Gaussian preconditioner narrows from 2.95 to about 0.45 cells and acts only on gradients. The optimizer uses cosine decay. The same standardized noise draw is reused across σ and shapes for a paired comparison.

| Body | σ | IoU | Dice | Chamfer | GPU velocity | GPU curl | Strict velocity | Strict curl | Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 0.001 | 0.7488 | 0.8564 | 1.6956 | 0.02828 | 2.2614 | 0.01965 | 1.7881 | 20.48 |
| L | 0.005 | 0.7524 | 0.8587 | 1.6638 | 0.02811 | 2.2579 | 0.01958 | 1.7954 | 19.02 |
| L | 0.010 | 0.7561 | 0.8611 | 1.7153 | 0.02824 | 2.2676 | 0.01966 | 1.8080 | 19.09 |
| Pair | 0.001 | 0.9571 | 0.9781 | 0.1237 | 0.02033 | 1.8075 | 0.01575 | 1.4575 | 17.06 |
| Pair | 0.005 | 0.9571 | 0.9781 | 0.1237 | 0.02024 | 1.8020 | 0.01573 | 1.4586 | 16.98 |
| Pair | 0.010 | 0.9691 | 0.9843 | 0.0856 | 0.02021 | 1.8005 | 0.01573 | 1.4617 | 17.08 |

The L fit adds a false upstream bulge and a small patch at the inlet. These features persist across the three noise levels and increase its boundary error. The small rise in overlap with noise is specific to this one draw. The sweep gives no estimate of sampling uncertainty, uniqueness or performance on experimental measurements.

![Fine sharp masks, probe positions, recovered permeability and noise dependence](outputs/v040_nontwin_256_tomography.png)

**Reading the maps.** Orange dots mark sensors and orange outlines show the true boundaries over recovered permeability. Navy indicates low permeability and white indicates fluid. The plots compare boundary error and GPU velocity RMSE for the L (teal circles) and pair (purple squares). All maps in this report have x increasing rightward and y upward.

## 2 · Fifty-step 4D-Var from the far wake

The hidden disk has center (0.32, 0.46), radius 0.087, U = 1.05 and μ = 0.0011. Diameter-based Re is 166.1. The 128² oracle advances 100 steps, recording every second step. The 64² inverse interval is 0.30/64. All 16 probes are at x = 0.556, 0.625, 0.735 or 0.884 and y = 0.349, 0.423, 0.511 or 0.593 with σ = 0.002. There are no near-body or upstream observations.

Both methods start at U = 0.92, μ = 0.0016 and a displaced disk (0.27, 0.51, 0.072). The parametric fit adjusts center and radius. The free-form fit starts from disk-shaped logits and optimizes the 2,048 cells in x < 0.50. Both optimize log U and log μ jointly. Single-shot uses 24 updates on all 50 frames. Progressive uses eight updates on each prefix of 10, 25 and 50 frames, carrying Adam moments forward. Each trial restarts at time zero. Both checkpoint every ten observation intervals and backpropagate through the full active prefix.

| Shape model | Horizon | IoU | Dice | U (error) | μ × 10³ (error) | Velocity RMSE | Curl RMSE | Final probe MSE | Fit (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Disk | 50 | 0.6847 | 0.8128 | 1.0628 (1.22%) | 1.8380 (67.09%) | 0.01975 | 0.6836 | 3.219e-4 | 79.43 |
| Disk | 10 → 25 → 50 | 0.6583 | 0.7940 | 1.0526 (0.25%) | 1.8143 (64.93%) | 0.01748 | 0.6826 | 3.366e-4 | 45.75 |
| Pixels | 50 | 0.3178 | 0.4824 | 1.0453 (0.45%) | 1.8824 (71.13%) | 0.02768 | 0.8746 | 4.466e-4 | 80.91 |
| Pixels | 10 → 25 → 50 | 0.2210 | 0.3620 | 1.0477 (0.22%) | 1.8634 (69.40%) | 0.02171 | 0.8022 | 9.922e-4 | 46.91 |

The fitted disks (x, y, radius) were (0.2950, 0.4646, 0.0847) for single-shot and (0.2917, 0.4583, 0.0890) for progressive assimilation. Both put the disk too far upstream. Progressive assimilation cut runtime by about 42% and improved both wake errors, while single-shot obtained lower final probe MSE and better overlap. The pixel fits placed spurious solid material at the inlet and recovered little of the body despite accurately matching inlet speed. Every fitted μ moved farther from truth than the initial guess. These results show weak joint recovery of viscosity and geometry.

The window lasts 0.234375 time units, about 1.41 disk diameters of bulk travel. Downstream reference curl RMS away from the walls (x ≥ 0.55, 1/16 ≤ y ≤ 15/16) grew from 0.00086 to 0.0495 to 0.860 at frames 10, 25 and 50. This is an asymmetric developing wake. The initial pressure projection already conveys obstacle information downstream, and the upwind stencil adds numerical diffusion. These data cannot establish periodic shedding or inference by advection alone. The single-shot and progressive fits use equal update counts and different amounts of rollout work.

![True and recovered wake curl at steps 10, 25 and 50, estimated conditions and convergence](outputs/v040_long_horizon_vortex_4dvar.png)

Gold dots locate the downstream sensors. In both wake figures, navy marks solids and gold contours outline sharp truth. Curl is blue for negative and red for positive, with symmetric limits rounded up from the 98th percentile of absolute reference curl in each figure. The log plots show unpenalized MSE on the active window. Dotted lines mark changes of horizon.

## 3 · Learned adjoints on four unseen obstacles

[Training and evaluation](benchmarks/comparison_v040.py) use 36 randomized 128² sharp-mask trajectories, nine each for ellipses, tilted bars, L-shapes and pairs. Training draws U uniformly in [0.85, 1.15] and μ in [0.001, 0.0022]. The four fixed test masks are distinct from every training mask. These are geometry holdouts within the same shape families. The report includes mask hashes, conditions and loss histories.

The [V4 models](src/pxd_fluid_world/world_model.py) share initial weights and minibatches. A three-resolution FiLM U-Net with width 24 and four Fourier modes takes velocity, static geometry, α, 1 − α and both spatial slopes of α. It combines a learned correction and eddy viscosity with CFL-limited transport and Brinkman drag. `PxDFluidWorldModelV4` projects with variable α and an XL pressure warm start. `UnconstrainedFluidBaselineV4` (No SCF) retains boundary enforcement and skips the projection. Weights are float32 and MAC states are float64.

Training uses six trajectories per batch from plug flow, with 96 one-step, 64 two-step and 48 four-step updates. The loss is mean squared cell velocity error against conservatively restricted fine truth. Adam decays from 0.001 to 0.00006 with gradient norm clipping at 1. Each network has 79,395 parameters. Generating the training trajectories took 15.97 s. Training took 27.86 s for PxD and 2.80 s for No SCF.

For each test, all engines receive the same four noisy velocity snapshots at the 24 tomography sites (σ = 0.002), separated by 0.17/64. They fit 4,096 blank-start logits, log U and log μ for 48 updates from U = 1, μ = 0.0016. The fine PDE adjoint is a differentiable first-order porous solver at 128². Each logit covers a 2 × 2 block, with two half-steps per observation. The neural engines take one 64² step. Reusing the same α for both half-steps changes the effective drag per interval. The comparison measures end-to-end inversion with these discretizations.

Test conditions (U, μ) were disk (0.96, 0.0015), bar (1.07, 0.0019), L (1.02, 0.0012), and pair (0.94, 0.0017).

| Test | Adjoint | IoU | Dice | U err. % | μ err. % | GPU velocity | GPU curl | Strict velocity | Strict curl | Peak div. | Fit (s) | PDE / fit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Disk | PDE | 0.9200 | 0.9583 | 0.72 | 7.14 | 0.00543 | 0.1711 | 0.00537 | 0.1725 | 4.97e-14 | 21.70 | 1.00× |
| Disk | PxD | 0.8246 | 0.9038 | 1.50 | 17.14 | 0.01161 | 0.2918 | 0.01099 | 0.2993 | 2.26e-14 | 10.24 | 2.12× |
| Disk | No SCF | 0.6696 | 0.8021 | 1.87 | 8.33 | 0.03007 | 0.6931 | 0.03028 | 0.7337 | 6.31e+1 | 1.53 | 14.23× |
| Bar | PDE | 0.5980 | 0.7485 | 3.51 | 4.23 | 0.04562 | 2.5077 | 0.04589 | 2.7423 | 6.39e-14 | 23.28 | 1.00× |
| Bar | PxD | 0.4847 | 0.6530 | 4.25 | 7.83 | 0.07011 | 3.8231 | 0.07116 | 4.1939 | 2.93e-14 | 10.33 | 2.25× |
| Bar | No SCF | 0.3625 | 0.5321 | 5.79 | 21.38 | 0.24483 | 5.7283 | 0.24369 | 5.6165 | 5.94e+1 | 1.50 | 15.51× |
| L | PDE | 0.6068 | 0.7553 | 3.11 | 35.87 | 0.05663 | 3.5493 | 0.03172 | 0.6759 | 6.39e-14 | 23.22 | 1.00× |
| L | PxD | 0.5078 | 0.6736 | 4.97 | 46.98 | 0.07021 | 3.9441 | 0.04436 | 0.2946 | 3.55e-14 | 10.55 | 2.20× |
| L | No SCF | 0.3698 | 0.5399 | 6.21 | 36.14 | 0.20337 | 6.1879 | 0.20664 | 5.2922 | 6.72e+1 | 1.53 | 15.17× |
| Pair | PDE | 0.8000 | 0.8889 | 0.61 | 9.19 | 0.01507 | 1.0932 | 0.00828 | 0.3255 | 5.33e-14 | 21.83 | 1.00× |
| Pair | PxD | 0.7764 | 0.8741 | 3.62 | 0.53 | 0.03602 | 1.8305 | 0.02759 | 0.7744 | 2.26e-14 | 10.06 | 2.17× |
| Pair | No SCF | 0.8726 | 0.9320 | 0.63 | 9.34 | 0.05811 | 2.7040 | 0.03331 | 0.7750 | 6.20e+1 | 1.52 | 14.32× |

**What projection changed.** The PDE adjoint had the lowest GPU velocity and curl RMSE on each obstacle. PxD reduced mean velocity RMSE from 0.1341 for No SCF to 0.0470 and held peak divergence to 3.55 × 10⁻¹⁴. No SCF was fastest at 6.08 s total and attained the best pair IoU, but its peak divergence reached 67.15. It also introduced large false solids near the walls on the bar and L cases. The PDE and projected estimates also exhibit false positives. The measurements establish a conservation difference and an accuracy trade-off on these four short windows. They do not isolate the cause of any one reconstruction error.

The 2.19× speedup compares summed inversion times. Including PxD training and training-data generation brings its four-case cost to 85.02 s, before accounting for common test-data generation. A different number of inversions or longer trajectories could change the balance.

![Final vorticity and recovered masks for three adjoints on each unseen shape](outputs/v040_world_model_4dvar_comparison.png)

Resolution labels describe the native solver and silhouette. Curl maps share the 64² scoring grid. Panel (e) gives arithmetic means across cases for overlap and RMSE, the maximum divergence, summed fit times and ratios of summed times.

## Using the package

Python 3.10 or later is required. From the repository root, run the tests, a reduced CPU pipeline or the renderer for the committed GPU data.

```sh
python -m pip install -e ".[dev,figures]"
python -m pytest -q
python -m ruff check src tests scripts benchmarks
python benchmarks/run_v040_gpu_bench.py --fast-cpu
python scripts/render_v040_figures.py
```

Smoke mode reduces resolution, horizons, training and optimization. Its separate, ignored JSON only tests the pipeline. A minimal joint fit looks like this.

```python
import torch
import pxd_fluid_world as fw

torch.set_num_threads(1)
fine = fw.make_cylinder_domain(32, 32, lx=1, cx=0.31, cy=0.46, radius=0.10)
probes = fw.PhysicalProbeSpec(((0.56, 0.32), (0.61, 0.51), (0.82, 0.44)))
truth = fw.sample_sharp_nontwin_observations(
    fine, fw.condition_vector(1.05, 1, 0.0011, fine),
    steps=8, fine_dt=0.004, sample_every=2, probes=probes, noise_std=0.002, seed=7,
)
config = fw.LongHorizon4DVarConfig(
    dt=0.008, horizon_schedule=(2, 4), iterations=(2, 2),
    initial_geometry=(0.27, 0.51, 0.072), checkpoint_steps=2,
)
fit = fw.invert_long_horizon_vortex_4dvar(
    fw.make_tube_domain(16, 16, lx=1), probes, truth.observations, config=config,
)
print(fit.geometry, fit.u_in, fit.mu, fit.loss_history[-1])
```

Omit `initial_geometry` for pixel logits. Set `optimize_conditions=False` to fix the speed and viscosity at their initial values. For neural inversion pass a trained V4 instance as `model`. The model call is `model(u_mac, cond, grid, dt, alpha=alpha)`. Conditions are [U, ρ, μ, Re, Lx, Ly] with height-based Re in the feature vector. Axes are (x, y). A MAC pair has trailing shapes (nx+1, ny) and (nx, ny+1). Rollouts insert time immediately before the spatial axes and exclude the initial frame.

**Sternheimer implicit gradient.** With tentative velocity $f$ and arithmetic face weights $a$ from cell permeabilities, the pressure impulse satisfies $(-D a G)p=-Df$. The projected velocity is $f-aGp$. [MaskedEllipticSCF](src/pxd_fluid_world/elliptic_scf.py) uses a multigrid-preconditioned solve in these runs. Its custom backward solves one adjoint system per projected step and differentiates both the pressure coefficient and tentative momentum, without unrolling PCG. Checkpoint replay recomputes segment internals and initializes a fresh detached XL history per projected neural segment. The time derivative passes across segment boundaries. [CPU tests](tests/test_v040_nontwin_4dvar.py) compare α and condition derivatives with two-sided differences in float64 and check final-loss gradients with and without checkpointing.

## Reproduce the single-GPU measurements

All three experiments ran sequentially in hpc-cluster job **328592** on node01 with one NVIDIA L40 and eight CPU slots. The job used `/path/to/hpc_home/apps/mlip-gpu-env/bin/python` (Python 3.10.20, PyTorch 2.5.1+cu121, CUDA 12.1). The `nvidia-smi` monitor sampled at startup, every ten seconds and between experiments. It recorded 60 samples, zero other compute PIDs and zero query failures. Sampling can miss brief overlaps. A prior allocation on node14 exited at the occupancy check before any experiment ran. Total elapsed experiment times were 127.23 s for tomography, 257.74 s for the wake study and 185.95 s for training and comparison including data generation.

Prepare a small source archive locally. The benchmark generates its own trajectories.

```powershell
$remote = '/path/to/hpc_home/running/PxD_Fluid_World_v040'
$key = '~/.ssh/<HPC_SSH_KEY>'
$cluster = '<USER>@<HPC_HOST>'
ssh -o BatchMode=yes -i $key $cluster "mkdir -p $remote"
New-Item -ItemType Directory -Force data
tar -czf data/v040_code.tar.gz --exclude=__pycache__ src/pxd_fluid_world benchmarks/inverse_v040.py benchmarks/comparison_v040.py benchmarks/run_v040_gpu_bench.py benchmarks/run_v030_gpu_bench.py benchmarks/run_gpu_v040.sh
scp -o BatchMode=yes -i $key data/v040_code.tar.gz "${cluster}:$remote/"
```

Use the login node for file preparation, scheduler commands and monitoring. Check for an idle GPU before submitting. The measured job selected node01 with `-m node01`. The launcher rejects login hosts and refuses to start measurements on an occupied GPU.

```sh
cd /path/to/hpc_home/running/PxD_Fluid_World_v040
tar -xzf v040_code.tar.gz
source /opt/jhinno/unischeduler/etc/profile.unischeduler
jhosts -l
jjobs -u all -q gpu
jsub -q gpu -gpgpu 1 -n 8 -J pxd_fluid_v040 -o run.out -e run.err bash benchmarks/run_gpu_v040.sh
```

After successful completion, retrieve the report and render the three 600 dpi figures locally. Only the optional CPU replay needs the matching ignored model checkpoints.

```powershell
scp -o BatchMode=yes -i $key "${cluster}:$remote/benchmarks/v040_gpu_benchmark.json" benchmarks/
python scripts/render_v040_figures.py
New-Item -ItemType Directory -Force checkpoints
scp -o BatchMode=yes -i $key "${cluster}:$remote/checkpoints/v040_*.pt" checkpoints/
python benchmarks/replay_v040.py
```

The [replay](benchmarks/replay_v040.py) regenerates the sharp fields on CPU and uses the saved permeabilities rounded to seven decimal places. Across all 22 estimates the largest absolute differences from the original GPU RMSE at x ≥ 0.55 were 2.711e-6 for velocity and 1.013e-4 for vorticity. Strict wake metrics use the same replay without refitting.
