# PxD-Fluid-World 0.1.0

A PyTorch package for 2D incompressible flow under changing boundary conditions, fluid properties and geometry. A residual convolutional model predicts a velocity update on a coarse latent grid. A masked finite-volume pressure solve enforces mass conservation at every step, including inference. Both the model and a projected Navier–Stokes solver support gradients through multi-step rollouts.

## Install and verify

Use Python 3.10 or later. The synthetic workflow needs no dataset download.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests scripts benchmarks
pxd-fluid-bench --mode fast-cpu --output benchmarks/fluid_world_benchmark.json
```

The equivalent module invocation is `python -m pxd_fluid_world.cli --mode fast-cpu --output benchmarks/fluid_world_benchmark.json`. In an uninstalled checkout, set `PYTHONPATH=src` for that command.

## Python quickstart

```python
import torch
from pxd_fluid_world import (
    NS2DOracle, PxDFluidWorldModel, SparseSensorSpec, condition_vector,
    make_cylinder_domain,
)

torch.manual_seed(0)
torch.set_num_threads(1)
grid = make_cylinder_domain(16, 12)
speed = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
mu = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
cond = condition_vector(speed, 1.0, mu, grid)
oracle = NS2DOracle()
initial = oracle.initial_state(cond, grid)
target = oracle.rollout(initial, cond, grid, steps=3, dt=0.01)
model = PxDFluidWorldModel().double()  # newly initialized
states, pressure = model.rollout(initial, cond, grid, 3, 0.01, return_pressure=True)
print(grid.divergence(states).abs().max().item())
print(oracle.diagnostics(target, grid)["kinetic_energy"])

probes = SparseSensorSpec(((7, 3), (10, 4), (12, 9)))
loss = (probes.sample(states) - probes.sample(target).detach()).square().mean()
print(torch.autograd.grad(loss, (speed, mu)))
```

- The condition vector is `[u_bc, rho, mu, Re, lx, ly]` with $Re=|u_{bc}|\rho L_y/\mu$. The condition encoder uses log-scaled properties and mask statistics for FiLM modulation. The autoencoder sees fluid, driven and outlet masks, the boundary profile and both cell velocities. Its default stride is 2.
- A MAC state is a pair of tensors with shapes `(..., nx+1, ny)` and `(..., nx, ny+1)`. A rollout inserts the time axis before the two spatial axes and excludes the initial state. `mac_to_collocated` produces `(..., 2, nx, ny)`. Both conversion directions use interpolation, which smooths subcell structure.
- Use `make_cavity_domain`, `make_tube_domain`, `make_dam_domain` or `make_cylinder_domain`. Supply a Boolean `fluid_mask` and optional face masks to `MaskedMACGrid` for other layouts. `grid.with_profile(tensor)` multiplies the nominal speed by one value per inlet cell (`ny`) or lid cell (`nx`). A moving lid has zero normal velocity. Its tangential velocity enters the oracle through reflected ghost values.
- The oracle projects both explicit midpoint RK2 stages. Choose `dt` for the grid, speeds and kinematic viscosity. Check kinetic energy, enstrophy and divergence with `diagnostics`. For CUDA, move the grid, model and tensors to the same device.
- `SparseSensorSpec(..., include_pressure=True)` also gathers co-located pressures. `invert_operating_conditions` fits positive speed and viscosity in log coordinates using L-BFGS. Provide a fixed initial MAC state and observations shaped `(time, sensors, channels)`. For a complete noisy example see [run_inversion_demo](src/pxd_fluid_world/inverse_sensors.py).

## Projection and implicit derivatives

Let $f$ be the tentative MAC velocity with prescribed normal components inserted and solid fluxes set to zero. On free faces the divergence and gradient satisfy $D=-V^{-1}G^T W$. Outlet pressure is zero at a half-cell distance, so the outlet dual volume is half the interior value. For positive face coefficients interpolated from cell values, the pressure impulse solves

$$
A=-D\alpha G,\qquad
p=\arg\min_q\left(\tfrac12 q^T V A q + q^T V D f\right),\qquad
u=f-\alpha Gp.
$$

This gives $Ap=-Df$ and $Du=0$. For spatially varying $\alpha=1/\rho$, the corresponding velocity correction uses the $W/\alpha$ metric. An unweighted squared velocity residual would introduce a second factor of $\alpha$ in the normal equations. The linear term above includes the imposed inlet flux. Each closed fluid component needs balanced flux and gets its own mean-zero pressure gauge.

`MaskedEllipticSCF(grid).project((u, v), bc_flux, alpha)` returns a MAC pair and the pressure impulse. The default coefficient is 1. Use a scalar, `(..., 1, 1)` or a cell field. The steppers divide the impulse by `dt` when returning pressure. The batched Jacobi-PCG implementation accumulates in double precision and refines the velocity residual on fine grids and for `float32`. On commensurate grids it also tries rounding a vertex streamfunction before differencing and retains the result only if it improves conservation within a small velocity tolerance. Absolute roundoff grows with speed divided by grid spacing. Use `float64` for tight tolerances on arbitrary grids.

The custom Sternheimer backward pass saves the pressure and face weights. For velocity and impulse cotangents $h,q$ it solves $A\lambda=q-G^T\alpha h$ once on the same pressure subspace. It returns the lifted flux gradient $h-D^T\lambda$ and differentiates the coefficient interpolation. No PCG iteration history is stored. Tests compare these first derivatives with central differences on both closed and open domains.

## CFDBench

```sh
python -m pip install -e ".[data]"
python scripts/download_cfdbench.py --problem cylinder --subset bc prop
pxd-fluid-bench --dataset cfdbench --data-root data/cfdbench --output benchmarks/cfdbench.json
```

The [CFDBench Hub dataset](https://huggingface.co/datasets/chen-yingfa/CFDBench/tree/main) distributes cylinder subsets separately. Cavity, tube and dam require downloading the selected problem archive even for one subset. The script caches archives under `data/cfdbench/.archives` and extracts selected files to `{problem}/{bc,geo,prop}/caseXXXX/{u.npy,v.npy,case.json}`.

`CFDBenchDataset(root, problems="cylinder", subsets=["bc", "prop"], frames=5)` reads a prefix from memory-mapped arrays and converts disk order `(T,y,x)` to `(T,x,y)`. It uses geometry metadata first, then persistent zero velocities when obstacle metadata is missing. Stagnant fluid can be ambiguous in that fallback. `SyntheticCFDBenchDataset` generates the same `(u_seq, v_seq, cond, fluid_mask, meta)` tuple from the oracle. Use matching frame counts and dimensions for default DataLoader collation.

The CLI evaluates up to four native cases with at least five frames, prioritizing different problems and subsets. Training and inversion remain synthetic. The fast run below is a conservation and differentiability check. Establishing generalization on CFDBench requires training and evaluating on its full prescribed splits.

## Measured fast CPU benchmark

[Recorded JSON](benchmarks/fluid_world_benchmark.json) · Python 3.12.3 · PyTorch 2.12.1+cpu · one thread · `float64` · seed 0 · **4.06326860000263 s** elapsed inside the benchmark.

Both 4,522-parameter networks start with identical weights and each receives eight Adam updates on four synthetic cases. Evaluation uses four held-out combinations of speed, density, viscosity and width, one per geometry, on 12 × 8 grids. Both models start from the same projected first frame and roll forward four steps at $\Delta t=0.01$. RMSE pools both velocity components over fluid cells. Peak divergence uses all MAC frames.

| Metric | PxD projection | Unconstrained baseline |
| --- | ---: | ---: |
| Maximum absolute divergence | 1.9990302815853234e-14 | 0.0689421230957604 |
| Velocity RMSE | 0.017710623577305393 | 0.017916996713087302 |
| Final velocity RMSE | 0.02405679743853706 | 0.024375180480128603 |
| Peak speed | 1.0719014978352237 | 1.0777916708814999 |

The inverse experiment uses four velocity probes over two oracle steps in an 8 × 6 tube with Gaussian noise of standard deviation 0.001. Starting from speed 0.8 and viscosity 0.035, L-BFGS used 16 objective evaluations and reached a mean squared residual of 1.132406655980248e-06.

| Parameter | Truth | Estimate | Absolute relative error |
| --- | ---: | ---: | ---: |
| Inlet speed | 1.1 | 1.0995568552422537 | 0.0004028588706785907 |
| Dynamic viscosity | 0.06 | 0.06028402687935482 | 0.00473378132258051 |
