# PxD-Fluid-World 0.2.0

A PyTorch package for conditioned 2D velocity prediction, masked pressure projection and inverse problems. The V2 stepper combines a FiLM U-Net with Fourier mixing, a local transport update and a differentiable multigrid pressure solve.

**On 12 held-out CFDBench cases**, the projected model had the lowest mean velocity NRMSE at step 40 in all three test groups. Both baselines were faster and more accurate at step 1. The eight-probe experiments below use simulated observations in a separate inverse problem.

[GPU measurements and plot data](benchmarks/v020_gpu_benchmark.json) · [Case split](benchmarks/splits_v020.py) · [Benchmark entry point](benchmarks/run_v020_gpu_bench.py) · [Original CPU report](benchmarks/fluid_world_benchmark.json)

## Install and run

Use Python 3.10 or later. The smoke test uses small synthetic grids and writes its own report.

```sh
python -m pip install -e ".[dev,data,figures]"
python -m pytest -q
python -m ruff check src tests scripts benchmarks
python benchmarks/run_v020_gpu_bench.py --fast-cpu
python scripts/render_v020_figures.py
```

The renderer reads the committed GPU report by default. To visualize the smoke run separately, add `--input benchmarks/v020_smoke_benchmark.json --output data/smoke_figures`. The legacy `pxd-fluid-bench --mode fast-cpu` command and V1 Python interfaces remain available.

## GPU measurements

The three experiments ran sequentially in hpc-cluster job **328488** on node18 with one NVIDIA L40, eight CPU slots, Python 3.10.20, PyTorch 2.5.1+cu121 and CUDA 12.1. Each timed GPU region synchronizes before and after measurement. The tables use this single run throughout. Earlier component jobs on node14 overlapped on the same GPU and had much longer solve times. They are excluded from these timings.

### Real CFDBench rollouts at 64 × 64

We used a fixed subset of the [interpolated CFDBench release](https://huggingface.co/datasets/chen-yingfa/CFDBench) with 12 tube and 12 cavity training cases spanning `bc`, `prop` and `geo`. The test groups each contain two different cases per problem. All test cases start at native frame 0, use the same interpolated MAC faces and predict 40 consecutive frames without teacher forcing. Targets are the original collocated velocities. The split is specific to this experiment.

| Group | Tube | Lid-driven cavity |
|---|---|---|
| In distribution | bc 0001, prop 0100 | bc 0031, 0039 |
| OOD properties | prop 0130, 0140 · Re 80, 90 | prop 0099, 0113 · Re 80,000, 100,000 |
| OOD geometry | geo 0168, 0172 · 3 × 0.3, 2.5 × 0.5 | geo 0010, 0011 · 0.03 × 0.04, 0.03 × 0.05 |

The largest training Re was 60 for tube and 50,000 for cavity, using the domain height as reference length. Geometry cases also change Re. Both problems have rectangular domains, so the geometry test covers unseen dimensions. Immersed cylinders are evaluated separately.

Each model received 240 Adam updates with the same case order and temporal windows, eight two-step sequences per batch and up to 81 frames per training case. We used seed 2026, a cosine schedule from 0.001, gradient norm clipping at 1 and batch velocity MSE divided by mean squared target velocity. The network uses float32 and the MAC state and conditions use float64. Both U-Nets have 138,499 parameters and share the same initialization. FNO2d has 139,394. Their training times were 21.67 s for PxD, 3.19 s for the unprojected U-Net and 2.46 s for FNO2d.

**Velocity error and final energy spectrum.** RMSE pools both velocity components across the grid at the stated frame. NRMSE divides by the reference RMS at that frame. Spectrum error is the relative L1 distance between final kinetic energies binned by rounded Fourier mode radius, including the mean. Each row averages four cases equally.

| Split | Model | RMSE 1 | NRMSE 1 | RMSE 40 | NRMSE 40 | Spectrum error |
|---|---|---:|---:|---:|---:|---:|
| ID | PxD V2 | 0.8899 | 2.6531 | 1.3500 | 0.3312 | 0.3498 |
| ID | No SCF | 0.5904 | 0.4514 | 1.5713 | 0.3774 | 0.3475 |
| ID | FNO2d | 0.5880 | 0.4380 | 1.4653 | 0.3864 | 0.4628 |
| OOD prop | PxD V2 | 0.4836 | 1.6994 | 0.4169 | 0.3197 | 0.2710 |
| OOD prop | No SCF | 0.1833 | 0.5063 | 0.4465 | 0.3395 | 0.2797 |
| OOD prop | FNO2d | 0.1793 | 0.4860 | 0.5620 | 0.4456 | 0.5125 |
| OOD geo | PxD V2 | 0.6274 | 2.8939 | 0.7195 | 0.4573 | 0.2884 |
| OOD geo | No SCF | 0.2801 | 0.5624 | 0.9894 | 0.6651 | 0.7229 |
| OOD geo | FNO2d | 0.2780 | 0.5564 | 0.8816 | 0.6644 | 0.6961 |

**Conservation and runtime.** Divergence and wall values are absolute maxima over all predicted MAC frames and all four cases. All models enforce zero normal velocity at solid faces including the lid. The projection additionally controls interior divergence. Runtime averages are per model frame. The last column averages each case's 128² RK2 step time divided by its 64² model frame time.

| Split | Model | Peak divergence | Wall normal speed | ms/frame | Fine step / frame |
|---|---|---:|---:|---:|---:|
| ID | PxD V2 | 4.48e-11 | 0 | 22.21 | 1.78× |
| ID | No SCF | 5.27e+05 | 0 | 2.35 | 16.73× |
| ID | FNO2d | 2.52e+05 | 0 | 2.00 | 20.09× |
| OOD prop | PxD V2 | 1.13e-11 | 0 | 23.52 | 1.73× |
| OOD prop | No SCF | 1.39e+05 | 0 | 2.45 | 16.57× |
| OOD prop | FNO2d | 6.36e+04 | 0 | 1.91 | 21.34× |
| OOD geo | PxD V2 | 3.72e-12 | 0 | 26.62 | 1.57× |
| OOD geo | No SCF | 1.94e+04 | 0 | 2.45 | 17.40× |
| OOD geo | FNO2d | 2.1e+04 | 0 | 1.83 | 23.22× |

The fine solver uses multigrid at both midpoint stages, one warm-up step and three timed steps per case. It takes a CFL-limited step while the model advances a 0.1 s snapshot interval. **These ratios compare cost per call.** They cannot establish speed at equal simulated duration or accuracy.

Two features of the data matter for interpretation.

- At the first target frame, tube mean axial speed was only 2.5–10.4% of the nominal inlet speed. The divergence-free projection immediately imposes through-flow across the tube. This mismatch helps explain its high one-step NRMSE. By frame 40 the reference means reached 77.9–98.3% of nominal.
- The two held-out cavity geometry cases specify `vel_top=1`, while their sampled top rows average about 9.9. We retained the metadata and raw targets. The example below misses much of the reference vortex even though the projected velocity conserves mass. The split averages do not imply a win on every case.

![Reference and predicted fields at step 40 on cavity geometry 0010 with error, divergence and spectrum](outputs/v020_cfdbench_ood_rollout.png)

The maps use normalized coordinates. Vorticity uses physical grid spacing and a common scale clipped at the pooled 97th percentile of absolute vorticity. The spectrum plot omits the zero shell.

### XL-PxD-SCF projection

A 50-step projected Euler rollout at each resolution uses a cylinder at diameter-based Re 200. Alternating wake vortices are seeded to break symmetry. This short experiment measures solver cost during a transient. It does not establish a naturally developed shedding frequency.

All methods project identical tentative velocities. Cold Jacobi advances the shared trajectory, the timed order rotates each step and warm-up is excluded. Counts include flux refinement. Times include the XL update. The maximum velocity difference from cold Jacobi was below 9 × 10⁻¹⁶.

| Grid | Solver | Mean PCG iterations | ms/solve | Speedup vs cold | Peak divergence |
|---|---|---:|---:|---:|---:|
| 64² | Cold Jacobi | 504.60 | 133.68 | 1.00× | 3.38e-14 |
| 64² | Warm Jacobi | 473.40 | 125.96 | 1.06× | 3.38e-14 |
| 64² | XL + multigrid | 34.50 | 29.73 | 4.50× | 2.98e-14 |
| 128² | Cold Jacobi | 1015.58 | 277.23 | 1.00× | 4.26e-14 |
| 128² | Warm Jacobi | 946.00 | 259.10 | 1.07× | 4.26e-14 |
| 128² | XL + multigrid | 40.38 | 35.55 | 7.80× | 3.47e-14 |

![Iterations and synchronized projection times over 50 steps at each resolution](outputs/v020_xl_scf_acceleration.png)

### Eight-probe inversion at 64 × 64

These are synthetic twin experiments on a unit square channel. The observation generator and inversion share the same discrete dynamics. Both fit only two-component velocities at eight cells with independent Gaussian noise of standard deviation 0.001. The optimizer sees the sparse time series. Full fields are used for evaluation. These tests measure recovery under a known forward model and a circular shape assumption.

| Parameter | Initial | Truth | Estimate | Relative error |
|---|---:|---:|---:|---:|
| Inlet speed | 0.82 | 1.1 | 1.099853 | 0.0133% |
| Dynamic viscosity | 0.0035 | 0.006 | 0.00598733 | 0.2111% |
| Cylinder radius | 0.086 | 0.115 | 0.114737 | 0.2290% |

**Operating conditions.** L-BFGS fit log speed and log viscosity over four RK2 steps from known plug flow, including wall-adjacent probes. The fit took 21.68 s with a probe MSE of 8.81 × 10⁻⁷.

**Hidden obstacle.** Six upwind steps combine implicit Brinkman drag and variable-coefficient projection. All probes are downstream of the true disk. Starting at (0.22, 0.44), the fit located the center at (0.340548, 0.540085) versus (0.34, 0.54), an error of **0.03546 cells** or 0.05541% of the domain width. The final velocity and vorticity RMSE were 0.001660 and 0.09069.

| L-BFGS gradient | Forward trajectories | Fit time |
|---|---:|---:|
| Sternheimer adjoint | 21 | 6.41 s |
| Batched central differences | 147 | 5.00 s |

The two fits agreed within 2 × 10⁻¹¹ in all three parameters. Finite differences computed the base and six perturbations together on the GPU and finished faster for this three-parameter fit. The adjoint used one seventh as many forward trajectories and required backward solves.

![Eight downstream sensors with the true, initial and recovered wakes and optimization histories](outputs/v020_hidden_obstacle_tomography.png)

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

Pass `p_init=history.step_predict()` and then call `history.update(p_star)` with the converged **impulse**. A new trajectory needs a fresh history. Warm starts are detached because the adjoint differentiates the converged solution. V2 handles the history automatically in `rollout`.

For a soft disk, `differentiable_obstacle_alpha` returns $\alpha_{min}+(1-\alpha_{min})\,\sigma(s(\|\mathbf r-\mathbf c\|-R))$ at cell centers. Here $s$ is inverse interface width. `obstacle_rollout` scales both tentative momentum and the pressure correction by face permeability. `invert_hidden_obstacle` fits bounded center and radius parameters with L-BFGS. The [inverse benchmark](benchmarks/inverse_v020.py) shows both this interface and `invert_operating_conditions`.

## Python example

```python
import torch
from pxd_fluid_world import (
    NS2DOracle, PxDFluidWorldModelV2, SparseSensorSpec,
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
model = PxDFluidWorldModelV2()  # newly initialized
states, pressure = model.rollout(initial, cond, grid, 3, 0.004, return_pressure=True)
print(grid.divergence(states).abs().max().item())

probes = SparseSensorSpec(((16, 8), (20, 12), (24, 21)))
loss = (probes.sample(states) - probes.sample(target).detach()).square().mean()
print(torch.autograd.grad(loss, (speed, mu)))
```

- Conditions are `[speed, density, dynamic viscosity, Re, Lx, Ly]` with $Re=|U|\rho L_y/\mu$. A MAC state has face shapes `(..., nx+1, ny)` and `(..., nx, ny+1)`. Rollouts insert time before the spatial dimensions and exclude the initial state. `mac_to_collocated` returns `(..., 2, nx, ny)`.
- The V2 U-Net downsamples twice and mixes low Fourier modes at the bottleneck. FiLM uses the conditions and mask statistics. A bounded neural residual spans the snapshot interval. Skew advection and nonnegative eddy viscosity contribute a CFL-limited explicit increment. This local physics update can cover less than the full snapshot interval.
- `UnconstrainedFluidBaselineV2` shares the U-Net, transport and boundary conditions with projection disabled. `FNO2dFluidBaseline` uses two conditioned full-resolution Fourier layers and a velocity residual. Both use the same prescribed face values as PxD.
- The reference oracle projects both RK2 stages. Choose a stable explicit step for the grid and flow. Use `MaskedMACGrid` for custom fluid and face masks, or the cavity, tube, dam and cylinder builders. `grid.with_profile(tensor)` scales the inlet or moving lid along its length. On CUDA put the model, grid and tensors on the same device.

## Data and reproduction

Download and prepare the data **locally**. The downloader extracts selected cases to `data/cfdbench/{problem}/{bc,geo,prop}/caseXXXX/`. Add `--keep-zip` to retain archives under `.archives`. Cylinder uses one ZIP per subset. The other three problems each have one root ZIP.

```sh
python scripts/download_cfdbench.py --problem tube cavity
python benchmarks/pack_v020_cases.py
```

The checked archives contained 175 tube and 158 cavity cases. Both velocity arrays have native float64 shape `(T, 64, 64)` in time, y, x order. `CFDBenchDataset(root, problems="tube", frames=5, dtype=torch.float64)` returns `(u, v, cond, fluid_mask, meta)` with velocity axes `(T, nx, ny)`. Choose a prefix that exists in every selected case. The loader retains optional source keys in `CFDBenchCase.parameters`, preserves the cavity `rotated` flag and uses geometry metadata for cylinder and dam masks. Persistent zero velocities are a fallback when mask parameters are missing. Stagnant fluid can be ambiguous. Ten tube property cases (0050–0059) record zero density and load with `valid_conditions=False`. Exclude them from time stepping.

| [Source archives](https://huggingface.co/datasets/chen-yingfa/CFDBench/tree/main) | SHA-256 checked against Hub LFS |
|---|---|
| tube.zip | `d2b8a65a7198a7af31556a4c47c688e4841a5e4143347a40fd29394b3b8861f6` |
| cavity.zip | `30db3e7db825fe30b5d762f397387fa349b862e5aa6407661d08a65810e223d0` |

The packer copies only the 36 case directories needed by the benchmark, truncating training to at most 81 frames and test cases to 41 frames without resampling. Transfer `src/`, the benchmark scripts and `data/v020_cases.zip` to the dedicated remote project directory, with the ZIP at its root. On the login node use only file preparation and scheduler commands.

```sh
cd /path/to/hpc_home/running/PxD_Fluid_World_v020
unzip -n v020_cases.zip
source /opt/jhinno/unischeduler/etc/profile.unischeduler
jsub -q gpu -gpgpu 1 -n 8 -J pxd_fluid_v020 -o run.out -e run.err bash benchmarks/run_gpu.sh
jjobs
```

The job script runs `/path/to/hpc_home/apps/mlip-gpu-env/bin/python` on the allocated compute node. Full mode requires CUDA. The recorded run requested node18 via `-m node18` to avoid overlap with an earlier job. After completion, copy `benchmarks/v020_gpu_benchmark.json` back and run the renderer locally. Training starts from scratch and no checkpoints are required. GPU timings and training results can vary across runs.

Dataset credit goes to Luo, Chen and Zhang, [CFDBench](https://github.com/luo-yining/CFDBench), distributed under [Apache-2.0](https://huggingface.co/datasets/chen-yingfa/CFDBench).
