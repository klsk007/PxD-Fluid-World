# PxD-Fluid-World 0.3.0

A PyTorch package for conditioned two-dimensional flow prediction and inverse problems. V3 learns a boundary profile from a single observation and the operating conditions, then projects staggered velocities with a differentiable pressure solver. A separate inverse solver fits one permeability per grid cell from noisy point measurements.

- **Flow prediction.** Across 21 held-out CFDBench cases, turning on boundary calibration reduced mean step-1 NRMSE from 1.556 to 0.395. PxD had the lowest step-40 NRMSE on 12 cases. FNO2d had the lowest overall mean.
- **Conservation.** PxD's largest discrete divergence was 5.82 × 10⁻¹¹. All three models kept wall and obstacle normal velocity at zero.
- **Tomography.** With 24 noisy velocity and pressure probes, 4,096 independent logits recovered an L-shaped body at IoU 0.905 and a staggered pair at 0.988. At 4,096 parameters, one adjoint gradient was 97.9× faster than all 8,193 batched finite-difference trajectories.

[GPU report and figure data](benchmarks/v030_gpu_benchmark.json) · [Case audit](benchmarks/v030_case_audit.csv) · [Fixed split](benchmarks/splits_v030.py) · [V2 measurements](V020_RESULTS.md) · [CPU reference](benchmarks/fluid_world_benchmark.json)

## Quick start

Python 3.10 or later is required. The CPU smoke run uses small synthetic grids. The figures in this README come from the committed GPU report.

```sh
python -m pip install -e ".[dev,data,figures]"
python -m pytest -q
python -m ruff check src tests scripts benchmarks
python benchmarks/run_v030_gpu_bench.py --fast-cpu
python scripts/render_v030_figures.py
```

## Four-problem CFDBench evaluation

The [benchmark](benchmarks/cfdbench_v030.py) trains on 41 cases and forecasts 40 consecutive snapshots on each of 21 held-out cases at 64 × 64. After the first frame, the models receive only their own predictions, static metadata and the initial boundary trace. Each of the 3,259 selected frame pairs has a unique SHA-256 digest.

| Problem | Training cases | ID · bc | OOD prop | OOD geo |
|---|---:|---|---|---|
| Cylinder | 9 | 0015 | 0071, 0072 | 0015, 0020 |
| Dam | 8 | 0010, 0020 | 0160 | 0208, 0219 |
| Tube | 12 | 0001 | 0130, 0140 | 0172, 0173 |
| Cavity | 12 | 0031, 0039 | 0099, 0113 | 0010, 0011 |

ID speeds fall within the training range. Every OOD property label exceeds the largest training Reynolds number for its problem, using domain height as the reference length. OOD geometry changes cylinder location or radius, dam dimensions or domain aspect ratio. Geometry can also change Re. The split and start frames are specific to this experiment.

### What the files measure

- **Cylinder.** The two distributed arrays behave as speed and axial velocity. A [comparison with the raw solver export](benchmarks/v030_cylinder_check.json) for bc 0010, frame 701, found RMSE 0.000153 and 0.000160 respectively in 3,866 occupied fluid bins. The transverse sign is missing. `estimate_cylinder_velocity` derives a signed proxy from the speed and axial component, integrating continuity from the lower wall with a mean correction to satisfy both walls. Its RMSE against the raw transverse component was 0.0106 for that snapshot. We use the proxy for initialization, training, curl and spectra. Primary NRMSE compares predicted speed and axial velocity with the two original masked channels. The report also includes Cartesian proxy NRMSE. Cylinder windows start at native frame 700 to capture the wake.
- **Dam.** All 100 property records in `dam.zip` (0070–0169) have identical velocity arrays despite differing metadata. SHA-256 over the full uncompressed NPY files gave a single digest per channel, beginning with `fb41114fbd8a` for u and `7af41c4e909e` for v. Training used frames 0–48 of prop 0121. Evaluation used frames 59–99 of prop 0160. This is a time holdout on a repeated trajectory. **It cannot establish generalization to new dam fluid properties.** All remaining dam, tube and cavity windows start at frame 0.
- **Geometry.** The loader transposes native float64 arrays from `(time, y, x)` to `(time, x, y)`. The cylinder center is at the physical origin in the selected cases. We use the radius and coordinate bounds at cell centers. Interpolation leaves nonzero samples inside the disk. The native dam uses a rectangle starting at x = 0.5, with inclusive edges at sample coordinates `(i dx, j dy)`. For the standard barrier, all 15 persistent zero cells fall inside it. For every selected obstacle case the raw interior RMS was lower for this mask than for its transpose. The loader zeros the solid cells before fitting and scoring.

### Training and calibration

`FluxCalibratedBC` combines initial and current driven profiles with a learned encoding of speed, density, viscosity, Re and box lengths. A bounded increment advances the observed bulk throughput toward the operating condition. The outlet correction preserves profile variation, and pressure projection can adjust the outlet freely. The cavity lid is tangential and its normal flux is zero. `extract_mac_boundary_flux` provides balanced MAC traces independently of the network.

All models used width 48, four Fourier modes, seed 2026, float32 networks, float64 MAC states and the same shuffled windows. Each problem received 384 updates. Each batch included two starts at the first available frame and six uniformly sampled starts with replacement. The 1-, 4- and 8-step stages lasted 512, 640 and 384 updates. Each window contributed relative velocity MSE plus 0.1 times relative first-difference MSE, averaged across the batch. Adam used cosine decay from 0.0008 to 0.00005 and gradient norm clipping at 1. Network gradients traverse the full temporal window. The implicit pressure derivative stores no PCG iterations.

| Model | Parameters | Updates | Training time (s) |
| --- | ---: | ---: | ---: |
| PxD V3 | 459,319 | 1,536 | 339.89 |
| No SCF | 459,319 | 1,536 | 82.29 |
| FNO2d | 461,430 | 1,536 | 54.59 |

The two U-Nets share initialization, three spatial resolutions, residual blocks, FiLM, bottleneck Fourier mixing, wall-distance features and a nonnegative eddy viscosity. Two CFL-limited skew transport substeps supply a local physical update that may span less than the snapshot interval. The learned residual covers the snapshot interval. Only PxD uses multigrid and an XL pressure warm start. FNO2d uses three full-resolution Fourier blocks. Both baselines receive the same trace inputs and boundary enforcement, with projection disabled.

### Measured forecast errors

NRMSE divides the two-channel RMSE by reference RMS at each frame. Curl RMSE uses fluid cells and physical grid spacing at step 40. Spectrum error is the relative L1 distance between final kinetic energy spectra in rounded Fourier shells including the mean. Each case carries equal weight within its group. Divergence and wall-normal speed are maxima over all frames and cases. Timing covers a synchronized free rollout after a single warm-up step per model and case.

| Group | Model | Step 1 | 5 | 10 | 40 | Curl RMSE | Spectrum | Peak div. | Wall | ms/frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ID | PxD V3 | 0.2945 | 0.3080 | 0.3108 | 0.4060 | 3550.98 | 0.3289 | 5.82e-11 | 0 | 28.69 |
| ID | No SCF | 0.2398 | 0.2016 | 0.2198 | 0.3590 | 3447.09 | 0.2860 | 4.83e+05 | 0 | 4.73 |
| ID | FNO2d | 0.2435 | 0.1969 | 0.2164 | 0.3214 | 2906.88 | 0.1455 | 3.80e+05 | 0 | 3.32 |
| OOD prop | PxD V3 | 0.3718 | 0.3394 | 0.2687 | 0.4155 | 1011.42 | 0.6153 | 1.46e-11 | 0 | 28.06 |
| OOD prop | No SCF | 0.2566 | 0.1621 | 0.1894 | 0.4704 | 1034.36 | 0.5943 | 9.54e+04 | 0 | 4.79 |
| OOD prop | FNO2d | 0.2546 | 0.1777 | 0.2022 | 0.3888 | 820.69 | 0.4637 | 9.42e+04 | 0 | 3.43 |
| OOD geo | PxD V3 | 0.4912 | 0.4936 | 0.5162 | 0.6359 | 311.33 | 0.6493 | 3.75e-12 | 0 | 29.49 |
| OOD geo | No SCF | 0.4236 | 0.4957 | 0.5369 | 0.5110 | 326.09 | 0.4199 | 2.49e+04 | 0 | 4.86 |
| OOD geo | FNO2d | 0.4189 | 0.4818 | 0.5267 | 0.5433 | 400.33 | 0.4488 | 3.98e+04 | 0 | 3.47 |
| Cylinder | PxD V3 | 0.0179 | 0.0477 | 0.0849 | 0.2244 | 54.58 | 0.1202 | 1.67e-13 | 0 | 37.52 |
| Cylinder | No SCF | 0.0172 | 0.0552 | 0.1006 | 0.2860 | 68.79 | 0.2224 | 7.90e+02 | 0 | 4.97 |
| Cylinder | FNO2d | 0.0185 | 0.0608 | 0.1055 | 0.2529 | 63.94 | 0.1591 | 5.45e+02 | 0 | 3.62 |
| Dam | PxD V3 | 0.3050 | 0.3119 | 0.3458 | 0.6760 | 13.91 | 0.9022 | 4.26e-14 | 0 | 30.36 |
| Dam | No SCF | 0.2679 | 0.3090 | 0.3498 | 0.4883 | 14.77 | 0.2685 | 2.20e+02 | 0 | 5.07 |
| Dam | FNO2d | 0.2690 | 0.3016 | 0.3171 | 0.4287 | 13.58 | 0.1612 | 1.45e+02 | 0 | 3.69 |
| Tube | PxD V3 | 0.9692 | 0.8644 | 0.6962 | 0.5639 | 18.58 | 0.5885 | 3.84e-14 | 0 | 19.06 |
| Tube | No SCF | 0.7655 | 0.5362 | 0.5248 | 0.3988 | 22.00 | 0.5285 | 1.21e+02 | 0 | 5.07 |
| Tube | FNO2d | 0.7569 | 0.5208 | 0.5541 | 0.3089 | 20.06 | 0.1199 | 1.55e+02 | 0 | 3.73 |
| Cavity | PxD V3 | 0.3064 | 0.3422 | 0.3733 | 0.5183 | 5073.53 | 0.5702 | 5.82e-11 | 0 | 28.30 |
| Cavity | No SCF | 0.2285 | 0.3012 | 0.3440 | 0.6116 | 5000.68 | 0.6896 | 4.83e+05 | 0 | 4.20 |
| Cavity | FNO2d | 0.2286 | 0.3107 | 0.3406 | 0.6739 | 4316.81 | 0.9182 | 3.80e+05 | 0 | 2.75 |

**Where calibration helps.** Disabling the trace at inference while holding the trained PxD weights fixed gives a direct check of the startup effect. With calibration, mean step-1 NRMSE fell from 4.905 to 0.969 on tube, from 1.212 to 0.305 on dam, and from 0.475 to 0.441 on the two geometry cavities. Those cavities specify lid speed 1 but have observed top-row means near 9.92. This comparison also changes the network's trace features and velocity scaling.

**Why tube startup is still hard.** At the first frame the tube contains a moving front. Exact incompressibility with impermeable side walls forces the mean axial velocity to be equal across all sections. Let $m(x)$ be the reference axial velocity averaged across each section and $R$ the two-component reference RMS. Averaging errors across each section gives the lower bound $\mathrm{NRMSE}\geq\mathrm{std}_x(m)/(\sqrt{2}\,R)$. The mean bound was **0.948** over five tubes. The unprojected models can fit this front more closely by permitting local divergence.

**Where projection helps.** At step 40, PxD led on mean cylinder and cavity NRMSE. It also had the lowest cylinder curl and spectrum errors. Large misses on dam and tube geometry cases outweighed those wins. Over all 21 cases mean step-40 NRMSE was **0.497 for PxD, 0.454 for No SCF and 0.428 for FNO2d**. The projected model was slower and did not attain the goal of lower short- and long-horizon error in every split. Curl magnitudes depend on velocity and grid spacing, so the high-speed small cavities strongly influence pooled curl RMSE.

![Four CFDBench geometry holdouts at step 40 with rollout errors and divergence](outputs/v030_four_problem_cfdbench.png)

**Geometry holdouts at step 40.** Panels (a), (b), (c) and (d) show estimated cylinder vorticity, dam vorticity, tube speed and cavity vorticity. Each row shows the first listed geometry case on normalized spatial axes. Navy marks solid cells. Red and blue indicate positive and negative curl, clipped at the reference 97th percentile of absolute curl. Tube speed runs from purple to yellow through the reference 99.8th percentile. Panels (e) and (f) show mean NRMSE and peak MAC divergence across all eight geometry holdouts. Teal, dashed orange and dash-dot purple denote PxD, No SCF and FNO2d.

## Free-form obstacle tomography

These [synthetic twin experiments](benchmarks/inverse_v030.py) use two-component velocity and pressure at 24 common near-body and downstream probe sites, 0.586% of the grid. Independent Gaussian noise has standard deviation 0.001 per channel. The same simulator generates and fits five snapshots starting from unit plug flow in a unit square channel. Density and inlet speed are 1, kinematic viscosity is 0.002 and the time step is 0.21/64. The sites were chosen to avoid both bodies. This tests recovery for two synthetic bodies with a common acquisition setup, with no claim of uniqueness or blind field validation.

`invert_freeform_obstacle_field` optimizes all 4,096 logits directly. Permeability is $\alpha=0.02+0.98\,\sigma(\theta)$ with uniform initial logit 4. The binary mask uses $\alpha<0.5$. The fit uses probe MSE with pressure residuals scaled by $5\Delta t$, mean Charbonnier TV (weight 0.24, smoothing 0.001), mean solid fraction (0.03) and mean $\alpha(1-\alpha)$ with weight rising linearly from 0 to 0.6 over the second half. All pixels remain active. A Gaussian gradient preconditioner narrows from 2.95 to about 0.45 cells. Adam uses a cosine learning rate from 1 toward 0.04, betas (0.9, 0.99) and epsilon 1e−10. Ground truth enters only the diagnostics.

| Shape | IoU | Dice | Velocity RMSE | Curl RMSE | Wake velocity RMSE | Wake curl RMSE | Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 0.90533 | 0.95031 | 0.027333 | 1.8597 | 0.011252 | 0.71943 | 41.96 |
| Pair | 0.98837 | 0.99415 | 0.0075935 | 0.63335 | 0.0022098 | 0.1612 | 39.53 |

Each fit includes 180 adjoint updates and one final forward evaluation, excluding observation generation. Errors use the final frame. The wake covers the downstream 3/8 of the domain. This short transient tests the flow after insertion of a porous body.

![Pixel permeability, probe sites, wakes, data misfit and mask overlap](outputs/v030_freeform_4096d_tomography.png)

**Recovery from noisy probes.** Panels (a) and (b) show the L-shaped body and staggered pair. Each upper row shows permeability from zero (navy) to one (white). Orange dots mark sensors and the orange contour marks the true mask on the estimate. Lower rows show signed curl in inverse time units, with symmetric limits rounded up from the 98th percentile of absolute reference curl. Panels (c) and (d) show weighted probe MSE and IoU over Adam updates for the L (teal) and pair (dashed purple).

## Gradient cost from 3 to 4,096 parameters

A separate float64 test times one gradient of clean velocity MSE at 24 probes over five steps. Three parameters describe a disk. Larger square parameterizations use bilinearly upsampled logits up to the direct 64 × 64 field. Both methods use the same point and target at each dimension. The adjoint takes one forward and one reverse pass. Central FD runs an unperturbed trajectory and every positive and negative perturbation in batches of at most 64. Perturbations are 1e−6 for the disk and 1e−5 for logits. One adjoint and one FD batch warm up each size. Memory is peak additional live CUDA tensor allocation during the timed evaluation.

| P | Adj. ms | FD ms | FD / adj. | FD runs | Rel. L2 | Subset L2 | Adj. MiB | FD MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 217.65 | 160.26 | 0.74× | 7 | 4.89e-10 | 4.89e-10 | 9.04 | 20.03 |
| 16 | 213.39 | 150.59 | 0.71× | 33 | 9.93e-10 | 9.93e-10 | 8.97 | 97.49 |
| 64 | 212.80 | 456.57 | 2.15× | 129 | 3.19e-10 | 3.91e-10 | 8.97 | 184.27 |
| 256 | 231.53 | 1440.66 | 6.22× | 513 | 1.45e-09 | 4.98e-09 | 8.97 | 184.43 |
| 1,024 | 209.27 | 5373.94 | 25.68× | 2,049 | 3.01e-09 | 6.68e-09 | 8.97 | 184.76 |
| 4,096 | 214.93 | 21048.81 | 97.93× | 8,193 | 5.39e-09 | 6.88e-09 | 8.94 | 184.30 |

The first sampled dimension where the adjoint was faster was **P = 64**. At P = 4,096 the adjoint took 214.93 ms versus 21.05 s for FD across 129 batches. The observed 97.93× speedup fell just short of the 100× target. The maximum relative L2 difference was 5.39e-09 over complete gradients and 6.88e-09 over random subsets of up to 16 coordinates. The number of adjoint passes stays constant as the parameter count grows. Actual time still depends on pressure conditioning, GPU and batching.

![Synchronized GPU gradient times and trajectory counts on log scales](outputs/v030_adjoint_vs_fd_scaling.png)

**One gradient evaluation.** Panel (a) compares measured milliseconds, and (b) counts forward plus reverse passes. Teal circles mark the implicit adjoint and orange squares mark batched central differences. The dotted line marks the first sampled dimension where the adjoint is faster. Segments connect measurements.

## Reproduce the GPU run

All three measurements ran sequentially in hpc-cluster job **328524** on node01, with one NVIDIA L40 and eight CPU slots. The job used `/path/to/hpc_home/apps/mlip-gpu-env/bin/python` (Python 3.10.20, PyTorch 2.5.1+cu121, CUDA 12.1). GPU regions synchronize before and after timing. The process monitor sampled at startup, every ten seconds and between experiments. It found no other compute PID in 66 samples, with 0 failed queries. These are single-run measurements on a shared queue. Sampling can miss brief overlaps.

Download the [interpolated CFDBench release](https://huggingface.co/datasets/chen-yingfa/CFDBench) on Windows. The range reader checks ZIP member CRCs and can also select individual cases. Use `--problem cylinder dam --keep-zip` for full archives. The optional channel check reads one member from the [raw export](https://huggingface.co/datasets/chen-yingfa/CFDBench-raw). The packer verifies masks, axes and frame uniqueness and writes only the selected windows.

```powershell
python scripts/download_cfdbench.py --v030
python scripts/check_cylinder_channels.py
python benchmarks/pack_v030_cases.py
$remote = '/path/to/hpc_home/running/PxD_Fluid_World_v030'
ssh hpc-cluster "mkdir -p $remote"
tar -czf data/v030_code.tar.gz --exclude=__pycache__ src/pxd_fluid_world benchmarks/*.py benchmarks/run_gpu_v030.sh
scp data/v030_code.tar.gz data/v030_cases.zip "hpc-cluster:$remote/"
```

Use the login node for file preparation and scheduling only. Check for an idle GPU and avoid overlapping jobs. The launcher rejects login hosts, requires one visible GPU in a scheduler allocation and checks for other GPU compute processes. The recorded job used `-m node01` to select an idle node.

```sh
cd /path/to/hpc_home/running/PxD_Fluid_World_v030
tar -xzf v030_code.tar.gz
unzip -n v030_cases.zip
source /opt/jhinno/unischeduler/etc/profile.unischeduler
jhosts -l
jjobs -q gpu
jsub -q gpu -gpgpu 1 -n 8 -J pxd_fluid_v030 -o run.out -e run.err bash benchmarks/run_gpu_v030.sh
```

After completion, fetch the report and render locally. The benchmark trains from scratch and writes ignored weights under `checkpoints/`. The figures use the JSON alone.

```powershell
scp "hpc-cluster:$remote/benchmarks/v030_gpu_benchmark.json" benchmarks/
python scripts/render_v030_figures.py
```

Dataset credit goes to Luo, Chen and Zhang, [CFDBench](https://github.com/luo-yining/CFDBench). Native `CFDBenchCase.load` retains the original channel order. The loader marks tube property cases 0050–0059 with zero density as invalid for time stepping.

## Projection and implicit derivatives

Let $f$ be the tentative MAC velocity with prescribed normal components inserted and solid fluxes set to zero. On free faces the divergence and gradient satisfy $D=-V^{-1}G^T W$. Outlet pressure is zero at a half-cell distance, so the outlet dual volume is half the interior value. For positive face coefficients interpolated from cell values, the pressure impulse solves

$$
A=-D\alpha G,\qquad
p=\arg\min_q\left(\tfrac12 q^T V A q + q^T V D f\right),\qquad
u=f-\alpha Gp.
$$

This gives $Ap=-Df$ and $Du=0$. For spatially varying $\alpha=1/\rho$, the corresponding velocity correction uses the $W/\alpha$ metric. An unweighted squared velocity residual would introduce a second factor of $\alpha$ in the normal equations. The linear term above includes the imposed inlet flux. Each closed fluid component needs balanced flux and gets its own mean-zero pressure gauge.

`MaskedEllipticSCF(grid).project((u, v), bc_flux, alpha)` returns a MAC pair and the pressure impulse. The default coefficient is 1. Use a scalar, `(..., 1, 1)` or a cell field. The steppers divide the impulse by `dt` when returning pressure. The batched PCG implementation accumulates in double precision and refines the velocity residual on fine grids and for `float32`. On commensurate grids it also tries rounding a vertex streamfunction before differencing and retains the result only if it improves conservation within a small velocity tolerance. Absolute roundoff grows with speed divided by grid spacing. Use `float64` for tight tolerances on arbitrary grids.

The custom Sternheimer backward pass saves the pressure and face weights. For velocity and impulse cotangents $h,q$ it solves $A\lambda=q-G^T\alpha h$ once on the same pressure subspace. It returns the lifted flux gradient $h-D^T\lambda$ and differentiates the coefficient interpolation. No PCG iteration history is stored. Tests compare these first derivatives with central differences on both closed and open domains.

### Multigrid and auxiliary pressure

`MaskedEllipticSCF` keeps Jacobi as the compatibility default. Set `preconditioner="multigrid"` for a symmetric geometric V-cycle with weighted Jacobi before and after the coarse correction. Restriction is the scaled transpose of masked, normalized bilinear prolongation. The hierarchy semi-coarsens elongated cells and reuses the unit-coefficient cycle for spatially uniform positive coefficients. A small positive shift regularizes the coarse inverse. The fine operator and stopping criterion are unchanged. `last_iters` and `last_refinement_iters` count the two forward solves.

`XLSCFState` initializes both auxiliary levels from the first converged impulse. For each subsequent step it predicts

$$
\tilde p_{t+1}=2\tilde p_t-\tilde p_{t-1}+\omega^2(p_t^*-\tilde p_t).
$$

Pass `p_init=history.step_predict()` and then call `history.update(p_star)` with the converged **impulse**. A new trajectory needs a fresh history. Warm starts are detached because the adjoint differentiates the converged solution. V2 and V3 manage the history automatically in `rollout`.

For a soft disk, `differentiable_obstacle_alpha` returns $\alpha_{min}+(1-\alpha_{min})\,\sigma(s(\|\mathbf r-\mathbf c\|-R))$ at cell centers. Here $s$ is inverse interface width. `obstacle_rollout` scales both tentative momentum and the pressure correction by face permeability. `invert_hidden_obstacle` fits bounded center and radius parameters with L-BFGS. The [inverse benchmark](benchmarks/inverse_v020.py) shows both this interface and `invert_operating_conditions`.

## Python example

```python
import torch
from pxd_fluid_world import (
    NS2DOracle, PxDFluidWorldModelV3, SparseSensorSpec,
    condition_vector, make_cylinder_domain,
)

torch.manual_seed(0)
torch.set_num_threads(1)
grid = make_cylinder_domain(32, 32)
speed = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
mu = torch.tensor(0.002, dtype=torch.float64, requires_grad=True)
cond = condition_vector(speed, 1.0, mu, grid)
oracle = NS2DOracle()
initial = oracle.initial_state(cond, grid)
target = oracle.rollout(initial, cond, grid, steps=3, dt=0.004)
model = PxDFluidWorldModelV3()  # newly initialized
states, pressure = model.rollout(initial, cond, grid, 3, 0.004, return_pressure=True)
print(grid.divergence(states).abs().max().item())

probes = SparseSensorSpec(((16, 8), (20, 12), (24, 21)))
loss = (probes.sample(states) - probes.sample(target).detach()).square().mean()
print(torch.autograd.grad(loss, (speed, mu)))
```

- Conditions are `[speed, density, dynamic viscosity, Re, Lx, Ly]` with $Re=|U|\rho L_y/\mu$. A MAC state has face shapes `(..., nx+1, ny)` and `(..., nx, ny+1)`. Rollouts insert time before the spatial dimensions and exclude the initial state. `mac_to_collocated` returns `(..., 2, nx, ny)`.
- The reference oracle projects both RK2 stages. Choose a stable explicit step for the grid and flow. Use `MaskedMACGrid` for custom fluid and face masks, or the cavity, tube, dam and cylinder builders. `grid.with_profile(tensor)` scales the inlet or moving lid along its length. On CUDA put the model, grid and tensors on the same device.
