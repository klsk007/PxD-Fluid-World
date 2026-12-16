# V050_UPGRADE_SPEC.md · `pxd_fluid_world` (`v0.5.0`)

## JCP-Ready Upgrade: Fast Cached Adaptive-Multigrid `PxD-SCF`, Second-Order MUSCL + IMEX-RK2, Jacobian-Matched `PxDFluidWorldModelV5` & Equal-Resolution 4D-Var Control Matrix on `hpc-cluster` GPU

### 1. Mission & Engineering Targets

Upgrade `pxd_fluid_world` in `G:\antigravity\PxD-Fluid-World` from `v0.4.0` to **`v0.5.0`**, resolving **all six P0/P1 bottlenecks** uncovered by the independent peer-review & code-performance audits and delivering four clear quantitative engineering targets on a single uncontended NVIDIA L40 GPU (`hpc-cluster`):

1. **Solver & GPU Engine Acceleration (`elliptic_scf.py`)**:
   - **Adaptive Multi-Level V-Cycle**: Remove the hard `depth == 2` coarsening cap so $256^2$ and $512^2$ grids coarsen adaptively down to $\le 16^2$ (`<= 256` coarse cells) with configurable smoothing sweeps (`nu=2` optional), eliminating the $256^2$ `310-iteration` cliff (target: **`< 45` primary PCG iterations** on $256^2$ masked L-shape and twin-body grids!).
   - **Block-Checked PCG (`check_interval=8`)**: Move `active.any()` host syncs outside every single iteration into blocks of 4–8 steps with safe denominators for converged batch entries, cutting GPU–CPU host synchronizations by **87.5%** while preserving identical stopping tolerances and $< 10^{-11}$ (`float64`) divergence.
   - **Per-Trial Immutable Plan Caching (`plan = solver.prepare(alpha)`)**: Precompute and reuse face weights, diagonals, multigrid hierarchy, and coarse factorization across all steps and checkpoint replays of a fixed-$\alpha$ rollout (cutting variable-$\alpha$ MG setups by **75%–98%** and coarse-matrix memory by up to $8\times$), while strictly preserving exact Sternheimer implicit autograd w.r.t. the true `alpha` tensor (never caching across optimizer steps!).
   - **Target**: Reduce V4/V5 single-case 4D-Var inversion time from `10.30 s` down to **`3–5 s`**!

2. **High-Order Low-Dissipation Physics & Consistent Parameterization (`oracle_ns2d.py`, `inverse_sensors.py`, `world_model.py`)**:
   - **Second-Order Conservative MUSCL Advection + Smooth Limiter** (`advection_scheme="muscl"`, smooth van Albada / van Leer limiter for smooth differentiability) + **Second-Order L-Stable IMEX-RK2 Brinkman Integrator**, replacing the default `upwind_fraction=1.0` first-order upwind scheme whose artificial viscosity was `7.46×` larger than physical $\mu$ on $64^2$!
   - **Decoupled Physical Brinkman Parameterization**: Separate solid occupancy $\chi(\boldsymbol{\theta}) = \sigma(-\boldsymbol{\theta})$, physical drag $\kappa = \kappa_{\max}\chi^p$, and substep permeability $\alpha_{\mathrm{sub}} = (1 + \Delta t_{\mathrm{sub}}\kappa)^{-1}$ so different substep counts and resolutions solve the **identical physical drag**.
   - **Unified Geometry Threshold**: $\chi = (1-\alpha)/(1-\alpha_{\min}) \ge 0.5$ consistently across training masks, downsampled truth, and evaluation.
   - **Differentiable $\alpha$-Weighted Projected Initialization**: Replace $t=0$ plug-flow-through-obstacle initialization with differentiable `solver.project(zeros, bc_flux=flux, alpha=alpha, plan=plan)` (preserving gradients w.r.t. $\alpha$ and $U_{\mathrm{in}}$).

3. **Jacobian-Matched Neural World Model (`PxDFluidWorldModelV5`) & Decoupled 4D-Var Optimizer (`world_model.py`, `inverse_sensors.py`)**:
   - Implement **`PxDFluidWorldModelV5`** (and parameter-matched **`UnconstrainedFluidBaselineV5`**) using:
     - Differentiable $\alpha$-weighted projected initialization, `plan = solver.prepare(alpha)` cached adaptive multigrid, second-order low-dissipation transport, and **Jacobian / Adjoint-Matching training loss** aligning model sensitivities $(\partial \mathbf{u}/\partial \log \mu,\ \partial \mathbf{u}/\partial \log U_{\mathrm{in}},\ \partial \mathbf{u}/\partial \alpha_{\mathrm{dir}})$ (via directional finite-difference/JVP tangents) against the fine-grid physical reference!
     - Target: Raise viscosity Jacobian cosine similarity from `0.518` to **`≥ 0.85`** and norm ratio from `0.198` to **`≥ 0.60`**!
   - Upgrade 4D-Var optimization in `inverse_sensors.py` with **decoupled condition learning rate / preconditioned L-BFGS-or-GN step** for $(\log U_{\mathrm{in}}, \log \mu)$ plus multi-scale coarse-to-fine geometry continuation, removing the Adam step-size ceiling on viscosity!

4. **Reviewer-Proof Equal-Resolution Control Matrix & Orthogonal Ablations (`benchmarks/run_v050_gpu_bench.py`)**:
   - **Experiment 1 — Full Orthogonal Solver Ablation ($64^2, 128^2, 256^2$, Uniform & High-Contrast Variable $\alpha$, + `prepare(alpha)` Caching)**:
     - Compare all combinations: `Cold Jacobi`, `Warm-1 Jacobi`, `Cold MG`, `Warm-1 MG`, `XL + MG` (explicitly isolating Multigrid vs Warm-1 vs XL!), plus timed breakdown (`mg_setup_ms`, `primary_pcg_ms`, `refinement_ms`, `adjoint_pcg_ms`, `iters`, `peak_mem_MiB`).
   - **Experiment 2 — The P0 Equal-Resolution 4D-Var Control Matrix (4 Unseen Sharp-Wall $128^2$ MUSCL-RK2 Obstacles)**:
     - Under **identical physical drag $\kappa$, identical projected initialization, identical probe data, and identical optimization budget**, compare ALL 6 methods side-by-side:
       1. `Fixed-Init Baseline` (no optimization reference);
       2. `Fine 128² PDE Adjoint` (high-res reference);
       3. **`Coarse 64² PDE Adjoint`** (the critical P0 control isolating resolution coarsening alone!);
       4. **`PxD V5 (Jacobian-Matched)`** (full V5 world model + cached adaptive MG Sternheimer adjoint);
       5. **`PxD V5 (MSE-Only)`** (same V5 without Jacobian Matching, isolating JM's impact!);
       6. **`No SCF V5`** (unconstrained matched V5 without projection).
     - Report: Mean IoU (target `≥ 0.71` for `PxD V5`), Dice, Chamfer, Strict Downstream Wake Velocity & Vorticity RMSE, **$U_{\mathrm{in}}$ & $\mu$ relative error (target `< 12%` $\mu$ error, strictly beating Fixed-Init Baseline!)**, **Viscosity Jacobian Cosine Similarity & Norm Ratio**, Peak Divergence, Per-case & Total Inversion Time (target `3–5 s`/case), and amortized cost including training!
   - **Experiment 3 — Second-Order MUSCL 50-Step Far-Downstream 4D-Var & 3-Seed Noise Robustness ($256^2 \to 64^2$)**:
     - **(3A)** Re-evaluate 50-step far-downstream 4D-Var using **MUSCL + IMEX-RK2 + decoupled condition optimizer**, comparing 1st-order upwind vs 2nd-order MUSCL on joint $(U_{\mathrm{in}}, \mu, \text{geometry})$ recovery (honestly reporting whether eliminating numerical diffusion unlocks true $\mu$ identifiability!).
     - **(3B)** Run a **3-seed independent noise sweep** ($\sigma \in \{0.001, 0.005, 0.01\}$, 3 distinct random noise draws per $\sigma$) on non-twin $256^2 \to 64^2$ tomography reporting **mean ± std**, plus a **single-step projection-only vs multi-step dynamics ablation** quantifying how much geometry information comes from $t=0$ elliptic pressure projection vs multi-step advection!

---

### 2. Strict Compatibility & Cluster Safety Rules

1. **Backward Compatibility**: Keep all **113** existing `v0.1.0`–`v0.4.0` unit tests passing 100%! Bump package version to `0.5.0`. Archive `v0.4.0` README into `V040_RESULTS.md`.
2. **Do NOT touch `G:\antigravity\MD World Model`**: Strictly read-only.
3. **`hpc-cluster` GPU Cluster Rules (STRICT)**:
   - SSH: `ssh <USER>@<HPC_HOST>`
   - **NEVER run PyTorch training, GPU inference, or heavy compute on `login01`/`login02`.**
   - Remote dedicated directory: `/path/to/hpc_home/running/PxD_Fluid_World_v050/`
   - Remote GPU Python: `/path/to/hpc_home/apps/mlip-gpu-env/bin/python`
   - Submit a single uncontended NVIDIA L40 GPU job via `jsub -q gpu -gpgpu 1 -n 8 -J pxd_fluid_v050 -o run.out -e run.err bash benchmarks/run_gpu_v050.sh` (with `nvidia-smi` exclusivity verification just like `v0.3.0`/`v0.4.0`).

---

### 3. Verification & Visual Deliverables

1. **Unit & Numerical Convergence Tests (`tests/test_v050_upgrades.py`)**:
   - Manufactured solution spatial convergence test (`64²`, `128²`, verifying MUSCL order `~1.8–2.0`) and fixed-$\kappa$ temporal convergence test for IMEX-RK2;
   - `solver.prepare(alpha)` cached plan exact bit-level/tolerance equivalence with uncached `project(...)` AND exact Sternheimer gradient agreement against central finite differences (`rel_err < 1e-5` in `float64`);
   - Adaptive multi-level V-cycle test on $256^2$ (or $128^2$ fast CPU) verifying drastic iteration reduction vs `depth == 2` and block-checked PCG exactness;
   - `PxDFluidWorldModelV5` forward/backward + Jacobian-matching loss + decoupled physical $\kappa$ substep consistency test.
2. **Three 600 DPI Figures (`scripts/render_v050_figures.py` -> `outputs/`)**:
   - `outputs/v050_solver_ablation_256.png`: Orthogonal `Cold/Warm-1/XL × Jacobi/MG` ablation across $64^2, 128^2, 256^2$ + component timing breakdown (`mg_setup`, `pcg`, `adjoint`) + `prepare(alpha)` caching speedup;
   - `outputs/v050_equal_res_4dvar_matrix.png`: Equal-resolution P0 control matrix (`128² Fine PDE` vs `64² Coarse PDE` vs `PxD V5 JM` vs `PxD V5 MSE` vs `No SCF V5`) showing reconstructed obstacles, vorticity, IoU, $\mu$ error vs Fixed-Init, Jacobian cosine similarity, divergence, and wall-clock time;
   - `outputs/v050_muscl_long_horizon_and_noise.png`: 2nd-order MUSCL vs 1st-order upwind on 50-step far-downstream joint recovery + 3-seed noise robustness (`mean ± std`) & 1-step-projection vs multi-step ablation.
3. **Final Local Checks** (using `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`):
   - Sync `benchmarks/v050_gpu_benchmark.json` and `outputs/v050_*.png`;
   - `pytest -q` (100% pass, 0 failed, 0 skipped)
   - `ruff check src tests scripts benchmarks` (0 errors)
   - Update `README.md` honestly with exact `v0.5.0` GPU tables, honest caveats, and embedded figures;
   - Clean git commit on `main` in `G:\antigravity\PxD-Fluid-World` (do not push).
