# V020_UPGRADE_SPEC.md · `pxd_fluid_world` (`v0.2.0`)

## Flagship Upgrade: Cross-Geometry / Cross-$Re$ Generalization, `XL-PxD-SCF` Multigrid Acceleration & Sparse-Sensor Hidden-Obstacle / 4D-Var Inversion on Real CFDBench + `hpc-cluster` GPU

### 1. Mission & Scientific Objectives

Upgrade `pxd_fluid_world` in `G:\antigravity\PxD-Fluid-World` from the `v0.1.0` CPU proof-of-concept to **`v0.2.0`**, tackling two recognized hard problems in computational fluid dynamics and neural PDE surrogates on **$64 \times 64$ macroscopic multi-condition flows** (both real **CFDBench** data and $64 \times 64$ vortex-shedding / obstacle benchmarks executed on the **`hpc-cluster` GPU cluster**):

1. **Hard Problem 1 — Cross-Geometry (`geo`) & Cross-Reynolds (`prop` / `bc`) OOD Long-Horizon Rollout Stability**:
   - Pure neural surrogates (unconstrained U-Net / FNO) suffer from solid-wall penetration, mass-conservation drift ($\nabla \cdot \mathbf{u} \ne 0$), and long-horizon rollout blow-up or artificial viscosity smearing when generalizing to **unseen geometries** or **extrapolated Reynolds numbers / boundary conditions**.
   - By combining a **multi-scale FiLM U-Net + Spectral-Mixing backbone**, **skew-symmetric energy-consistent advection + nonnegative SGS eddy-viscosity dissipation** ($\nu_{\mathrm{SGS},\theta}(\mathbf{r}) \ge 0$), and **inference-time `XL-PxD-SCF` masked variational pressure projection**, `PxDFluidWorldModelV2` guarantees machine-precision incompressibility, exact zero wall penetration on arbitrary unseen obstacle masks, and superior 50-step OOD rollout stability.
2. **Hard Problem 2 — Sparse-Sensor 4D-Var Assimilation & Hidden-Obstacle Tomography via Sternheimer Implicit Adjoint**:
   - Using **only 6–8 sparse, noisy downstream/interior velocity probes**, backpropagate end-to-end through multi-step rollouts and the zero-unroll Sternheimer implicit adjoint to:
     - **(A) Operating-Condition & 4D-Var Field Inversion**: Recover unknown inflow velocity $U_{\mathrm{in}}$ and viscosity $\mu$ (or $Re$) on $64 \times 64$ flows;
     - **(B) Differentiable Hidden-Obstacle Tomography**: Exploit `MaskedEllipticSCF`'s variable-coefficient $\alpha(\mathbf{r})$ Sternheimer adjoint via a smooth Brinkman permeability field
       $$\alpha(\mathbf{r}; x_c, y_c, R) = \alpha_{\min} + (1 - \alpha_{\min})\,\sigma\!\left(\frac{\|\mathbf{r} - (x_c, y_c)\|_2 - R}{\epsilon}\right) \in [\alpha_{\min}, 1]$$
       to recover an **unseen upstream cylinder obstacle's center and radius $(x_c, y_c, R)$** and reconstruct the full $64 \times 64$ wake field purely from downstream sparse probes!
3. **Algorithmic Solver Breakthrough — `XL-PxD-SCF` (Time-Reversible Auxiliary Pressure Extrapolation + Geometric Multigrid Preconditioner)**:
   - Eliminate the $O(N)$ Jacobi-PCG bottleneck on $64 \times 64$ / $128 \times 128$ grids by transferring PxD MD's `XL-BOMD` auxiliary-field extrapolation to fluid pressure projection (`XLSCFState`: $\tilde{p}_{t+1} = 2\tilde{p}_t - \tilde{p}_{t-1} + \omega_{\mathrm{XL}}^2(p_t^* - \tilde{p}_t)$ + optional dissipative stencil) combined with a **multi-level geometric V-cycle preconditioner** (weighted Jacobi smoother + masked restriction/prolongation) inside `MaskedEllipticSCF`.
   - Because the Sternheimer implicit adjoint depends **only** on the converged fixed point $p^*$, both warm-starting and multigrid preconditioning preserve exact zero-unroll gradients while cutting PCG iterations dramatically!

---

### 2. Strict Compatibility & Cluster Safety Rules

1. **Backward Compatibility**: Keep all 44 existing `v0.1.0` unit tests passing 100%! Bump package version to `0.2.0`.
2. **Do NOT touch `G:\antigravity\MD World Model`**: Strictly read-only.
3. **`hpc-cluster` GPU Cluster Rules (STRICT)**:
   - SSH command:
     ```bash
     ssh <USER>@<HPC_HOST>
     ```
   - **NEVER run PyTorch training, GPU inference, or heavy Python workloads on login nodes (`login01`/`login02`).** Login nodes are ONLY for `mkdir`, `rsync`/`scp`, archive extraction, and `jsub`/`jjobs`.
   - Submit all GPU compute jobs via `jsub`:
     ```bash
     source /opt/jhinno/unischeduler/etc/profile.unischeduler
     jsub -q gpu -gpgpu 1 -n 8 -J pxd_fluid_v020 -o run.out -e run.err run_gpu.sh
     ```
   - Dedicated remote working directory: `/path/to/hpc_home/running/PxD_Fluid_World_v020/`
   - Remote GPU Python interpreter: `/path/to/hpc_home/apps/mlip-gpu-env/bin/python` (verify `torch.cuda.is_available()` inside the `jsub` job).

---

### 3. Real HuggingFace `chen-yingfa/CFDBench` Archive Structure

Note the **actual** file layout on HuggingFace (`datasets/chen-yingfa/CFDBench`):
- Root archives:
  - `tube.zip` (~213 MB — contains `tube/{bc,geo,prop}/...`)
  - `cavity.zip` (~786 MB — contains `cavity/{bc,geo,prop}/...`)
  - `dam.zip` (~1.35 GB — contains `dam/{bc,geo,prop}/...`)
- Subdirectory archives:
  - `cylinder/geo.zip` (~2.41 GB), `cylinder/bc.zip` (~2.94 GB), `cylinder/prop.zip` (~6.67 GB)

Update `scripts/download_cfdbench.py` and `src/pxd_fluid_world/cfdbench.py` so:
1. `download_cfdbench.py` downloads the real `.zip` files (via `huggingface_hub.hf_hub_download` or direct HTTPS URL `https://huggingface.co/datasets/chen-yingfa/CFDBench/resolve/main/<path>`) and extracts them cleanly into `data/cfdbench/` (with `--keep-zip` optional flag to save disk space).
2. Inspect the real extracted `case.json`, `u.npy`, `v.npy` files from `tube.zip` and `cavity.zip` (and `dam.zip` / `cylinder/geo.zip` if downloaded) and ensure `CFDBenchDataset` accurately parses all real metadata keys (`vel_in`, `density`, `viscosity`, `width`, `height`, `radius`, cylinder/dam obstacle masks, boundary types, etc.) and handles exact axis conventions `(T, H, W)` vs `(nx, ny)` cleanly!

---

### 4. Technical Deliverables (`src/pxd_fluid_world/`)

1. **`elliptic_scf.py` (`XL-PxD-SCF` Upgrade)**:
   - Add `p_init: Tensor | None = None` warm-start support and `preconditioner: Literal["jacobi", "multigrid"] = "multigrid"` (or configurable, keeping `"jacobi"` available and rock-solid) + `last_iters: int` diagnostic tracking on `MaskedEllipticSCF`.
   - Implement a clean, SPD-symmetric 2-to-3-level geometric V-cycle preconditioner on masked fluid grids so PCG remains strictly convergent (`rel_tol` unchanged, machine precision preserved!).
   - Add `XLSCFState` (`step_predict()` / `update(p_star)`) implementing time-reversible Extended-Lagrangian pressure impulse extrapolation across rollout steps.
2. **`world_model.py` (`PxDFluidWorldModelV2` & Baselines)**:
   - Implement `PxDFluidWorldModelV2` (`channels=32` or `48`, multi-scale FiLM U-Net encoder-decoder + 2D Fourier spectral mixing layer at the coarse bottleneck + nonnegative learned SGS eddy viscosity $\nu_{\mathrm{SGS},\theta}(\mathbf{r}) \ge 0$ + `MaskedEllipticSCF` projection with `XLSCFState` warm-start).
   - Implement matched-capacity baselines for fair scientific comparison:
     - `UnconstrainedFluidBaselineV2` (same multi-scale FiLM U-Net + spectral bottleneck, projection disabled);
     - `FNO2dFluidBaseline` (classic FiLM-conditioned 2D Fourier Neural Operator baseline without `PxD-SCF` projection).
3. **`inverse_sensors.py` (Hidden-Obstacle Tomography & 4D-Var Upgrade)**:
   - Add `differentiable_obstacle_alpha(grid, cx, cy, radius, sharpness=..., alpha_min=...)` producing smooth Brinkman permeability fields $\alpha(\mathbf{r}) \in [\alpha_{\min}, 1]$.
   - Add `invert_hidden_obstacle(...)`: Given sparse downstream velocity observations on a $64 \times 64$ channel flow past an unknown circular obstacle, recover `(cx, cy, radius)` (and optionally `u_in`) via Adam / L-BFGS using exact end-to-end gradients through multi-step rollout + `MaskedEllipticSCF` variable-`alpha` Sternheimer adjoint!

---

### 5. GPU Benchmark Suite & Visual Showcase (`benchmarks/` & `scripts/`)

Create `benchmarks/run_v020_gpu_bench.py` (with both full GPU mode for `hpc-cluster` and a `--fast-cpu` smoke flag) and execute the full GPU benchmark on **`hpc-cluster`** using real downloaded CFDBench data (`tube` + `dam` or `cavity`/`cylinder`, at least **2 distinct real CFDBench problems across `bc`, `prop`, and `geo` splits**, including **held-out OOD `geo` and OOD `prop` cases**!):

1. **Experiment 1 — `XL-PxD-SCF` Multigrid + XL Warm-Start Convergence ($64 \times 64$ & $128 \times 128$)**:
   - Measure average PCG iterations per step and GPU/CPU ms/step across a 50-step $64 \times 64$ cylinder vortex-shedding rollout comparing:
     - Cold Jacobi-PCG (`v0.1.0` baseline)
     - Warm-started Jacobi-PCG (`p_init = p_{t-1}`)
     - `XL-PxD-SCF` (Multigrid V-cycle + `XLSCFState` extrapolation).
2. **Experiment 2 — Real CFDBench $64 \times 64$ Multi-Condition & OOD Generalization (Long-Horizon Rollout, 40–50 steps)**:
   - Train `PxDFluidWorldModelV2`, `UnconstrainedFluidBaselineV2`, and `FNO2dFluidBaseline` on GPU under identical training budgets on real CFDBench trajectories.
   - Evaluate on:
     - **In-Distribution test cases**;
     - **OOD `prop` (unseen higher/extrapolated Reynolds numbers)**;
     - **OOD `geo` (unseen domain/obstacle geometries)**.
   - Report quantitative metrics: 1-step & 40/50-step rollout Velocity NRMSE / RMSE, Maximum Discrete Divergence $\|\nabla \cdot \mathbf{u}\|_\infty$, Solid-Wall / Obstacle Normal Penetration Flux, Kinetic Energy Spectrum $E(k)$ error, and inference speedup vs fine-grid NS solver.
3. **Experiment 3 — Sparse-Sensor 4D-Var & Hidden-Obstacle Tomography ($64 \times 64$)**:
   - **(3A) Real-Scale Condition Inversion**: Recover unseen `(u_in, mu)` on $64 \times 64$ flow from 8 noisy sparse probes.
   - **(3B) Upstream Hidden-Obstacle Tomography**: From **only 8 downstream wake velocity probes** (with Gaussian sensor noise), recover an unseen upstream cylinder's `(cx, cy, radius)` and reconstruct the full $64 \times 64$ velocity/vorticity field via Sternheimer implicit adjoint, reporting center localization error (in grid cells / `%` of domain), radius relative error (`%`), and wall-clock time vs finite-difference black-box optimization!

4. **Publication-Quality Figures (`scripts/render_v020_figures.py` -> `outputs/`)**:
   - Render 3 clean multi-panel diagnostic figures synced to `outputs/`:
     - `outputs/v020_cfdbench_ood_rollout.png`: Ground-truth CFDBench vs `PxDFluidWorldModelV2` vs `Unconstrained` / `FNO2d` on unseen OOD geometry/Re long-horizon rollout (velocity/vorticity fields + rollout error curve + divergence/energy spectrum).
     - `outputs/v020_hidden_obstacle_tomography.png`: True hidden obstacle & wake vs initial guess vs Sternheimer-adjoint reconstructed obstacle `(cx, cy, R)` & full wake field using only 8 sparse downstream sensors + optimization trajectory.
     - `outputs/v020_xl_scf_acceleration.png`: PCG iteration count & solve time comparison across Cold Jacobi, Warm Jacobi, and `XL-PxD-SCF` Multigrid over rollout steps.

---

### 6. Final Verification Checklist

1. Sync `benchmarks/v020_gpu_benchmark.json` and `outputs/*.png` (do not commit multi-GB raw CFDBench data or huge checkpoints; keep `data/` and large `.pt` in `.gitignore`).
2. Add unit tests in `tests/test_v020_upgrades.py` covering:
   - Multigrid-PCG + `XLSCFState` exact convergence & exact Sternheimer adjoint gradient match against finite differences;
   - `PxDFluidWorldModelV2` & `FNO2dFluidBaseline` forward/backward shapes and exact $\nabla \cdot \mathbf{u} = 0$ on $32 \times 32$ / $64 \times 64$;
   - Differentiable Brinkman obstacle tomography gradient check & fast CPU hidden-obstacle recovery smoke test;
   - Real CFDBench schema compatibility test.
3. Run locally with `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`:
   - `pytest -q` (100% pass, 0 skipped, 0 failures, fast `< 30 s` on CPU)
   - `ruff check src tests scripts benchmarks` (0 errors)
4. Update `README.md` with `v0.2.0` architecture, real GPU + real CFDBench benchmark tables from `benchmarks/v020_gpu_benchmark.json`, and figure embeds.
5. Commit cleanly to `main` in `G:\antigravity\PxD-Fluid-World` (do not push).
