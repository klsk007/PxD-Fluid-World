# V030_UPGRADE_SPEC.md · `pxd_fluid_world` (`v0.3.0`)

## Flagship Release: Full 4-Problem Real CFDBench (`cylinder`, `dam`, `tube`, `cavity`) with Flux-Calibrated Boundary Dynamics & $4{,}096$-Parameter Free-Form Hidden-Obstacle Field Tomography on `hpc-cluster` GPU

### 1. Mission & Scientific Objectives

Upgrade `pxd_fluid_world` in `G:\antigravity\PxD-Fluid-World` from `v0.2.0` to **`v0.3.0`**, closing every scientific gap identified in `v0.2.0` and delivering two decisive breakthroughs on `hpc-cluster` GPU:

1. **Breakthrough 1 — Full 4-Problem Real CFDBench (`cylinder` Karman Vortex Street + `dam` Step Separation + `tube` + `cavity`) & Transient Boundary-Flux Calibration (`PxDFluidWorldModelV3`)**:
   - Expand real CFDBench coverage from rectangular `tube`/`cavity` to **all four canonical CFDBench problems**, specifically adding **`cylinder` (bluff-body vortex shedding / Karman vortex street across `bc`, `prop`, `geo`)** and **`dam` (step/obstacle separated shear flow across `bc`, `prop`, `geo`)**!
   - **Solve the `v0.2.0` Step-1 Transient Mismatch**: In `v0.2.0`, blindly clamping frame-1 boundary fluxes to static nominal `case.json` metadata (`u_bc`) caused high 1-step NRMSE during `tube` startup ramp-up and `cavity/geo` rescaled-lid anomalies even though `PxD` won at step 40.
   - In **`PxDFluidWorldModelV3`**, introduce **Instantaneous Boundary-Trace & Mass-Balanced Outflow Calibration (`FluxCalibratedBC`)**:
     - Extract the actual boundary velocity trace directly from the observed frame $\mathbf{u}_t$ alongside `case.json` conditioning, predict a smooth, bounded boundary-profile transition $\hat{\mathbf{g}}_{t+1}$ toward the physical operating condition (preserving exact closed-domain flux balance $\sum_{\partial\Omega} \hat{\mathbf{g}}\cdot\mathbf{n}\,\mathrm{d}S = 0$ on closed cavities and free pressure-outlet balance on open `tube`/`dam`/`cylinder` channels), and project through `XL-PxD-SCF` (`multigrid` + `XLSCFState`).
     - Train with a **multi-step unrolled curriculum** (1-step $\to$ 4-step $\to$ 8-step unrolled rollout loss through the zero-unroll Sternheimer implicit adjoint, with velocity + spatial-gradient/vorticity supervision and larger GPU training budget ~1,500–2,500 updates at `channels=48`).
     - Goal: Achieve **both competitive/superior short-horizon (step 1–5) AND clearly superior long-horizon (step 40) NRMSE, vorticity/spectrum fidelity, zero solid/obstacle penetration, and machine-precision incompressibility ($< 10^{-10}$)** across ID, OOD `prop` (unseen higher $Re$), and OOD `geo` (unseen cylinder radii/positions, dam heights/widths, tube/cavity aspect ratios)!

2. **Breakthrough 2 — High-Dimensional Free-Form Non-Convex Obstacle Field Tomography ($64 \times 64 = 4{,}096$ Pixel-Wise Parameters via Sternheimer Implicit Adjoint)**:
   - In `v0.2.0`, 3-parameter circular disk inversion `(cx, cy, R)` required only $2P+1 = 7$ perturbed trajectories, allowing GPU-batched central finite differences to run in 5.0 s vs 6.4 s for the adjoint.
   - Now eliminate ALL parametric shape priors and solve **Free-Form $4{,}096$-Dimensional Pixel-Wise Brinkman Permeability Tomography (`invert_freeform_obstacle_field`)**:
     - Parameterize an arbitrary unknown obstacle geometry directly on the $64 \times 64$ grid via pixel logits $\boldsymbol{\theta} \in \mathbb{R}^{64 \times 64}$ ($P = 4{,}096$ parameters):
       $$\alpha_{i,j}(\boldsymbol{\theta}) = \alpha_{\min} + (1 - \alpha_{\min})\,\sigma(\theta_{i,j}) \in [\alpha_{\min}, 1]$$
       coupled to multi-step $64 \times 64$ channel-flow dynamics (`obstacle_rollout` + variable-coefficient `MaskedEllipticSCF` projection).
     - Reconstruct **non-convex / multi-body hidden obstacles** that no single-circle model could ever represent:
       - **Case A**: Hidden **non-convex L-shaped / crescent bluff body**;
       - **Case B**: Hidden **twin staggered obstacles** (two separate bodies casting an interfering wake);
       using **sparse noisy interior/wake velocity (+ optional pressure) sensors** (e.g., 16–24 sparse probes = $< 0.6\%$ of grid cells, Gaussian noise $\sigma = 10^{-3}$) plus smooth Charbonnier Total-Variation (TV) and fluid-clear sparsity regularization.
     - **Quantitative Complexity Scaling Benchmark ($P \in \{3, 16, 64, 256, 1024, 4096\}$)**:
       - Measure actual GPU wall-clock time and forward/backward rollout counts for **one exact gradient evaluation** of Sternheimer Implicit Adjoint ($O(1)$ rollouts: 1 forward + 1 backward at every $P$) vs. Batched Central Finite Differences ($2P + 1$ forward rollouts: **8,193 rollouts per single gradient step at $P = 4{,}096$**!), proving **$> 50\times\text{–}200\times$ measured GPU speedup** at $P = 4{,}096$ while matching FD gradients to $< 10^{-6}$!

---

### 2. Strict Compatibility & Cluster Safety Rules

1. **Backward Compatibility**: Keep all **72** existing `v0.1.0` + `v0.2.0` unit tests passing 100%! Bump package version to `0.3.0`.
2. **Do NOT touch `G:\antigravity\MD World Model`**: Strictly read-only.
3. **Network & `hpc-cluster` GPU Cluster Rules (STRICT)**:
   - Note: `hpc-cluster` compute/login nodes do **NOT** have direct internet access to `huggingface.co`. Always **download CFDBench data locally** on Windows (`G:\antigravity\PxD-Fluid-World\data\`), pack the selected benchmark cases into a compact `.zip` archive, and `scp` to `/path/to/hpc_home/running/PxD_Fluid_World_v030/`.
   -Tip for large HuggingFace ZIPs (`dam.zip` 1.35 GB, `cylinder/geo.zip` 2.41 GB, `cylinder/bc.zip` 2.94 GB, `cylinder/prop.zip` 6.67 GB):
     - Local `G:` drive has $> 1.7\ \mathrm{TB}$ free, so downloading `dam.zip` and `cylinder/{geo,bc}.zip` directly is totally fine; AND for large ZIPs like `cylinder/prop.zip` (6.67 GB) — or any remote ZIP on HuggingFace — Python HTTP `Range` requests on the ZIP central directory (or full download) can extract the exact needed subset of cases (`u.npy`, `v.npy`, `case.json`) cleanly and verify integrity! Support selective or full extraction cleanly in `scripts/download_cfdbench.py`.
   - **NEVER run PyTorch training, GPU inference, or heavy compute on `login01`/`login02`.**
   - Submit all GPU jobs via `jsub` on `/path/to/hpc_home/running/PxD_Fluid_World_v030/` using `/path/to/hpc_home/apps/mlip-gpu-env/bin/python`:
     ```bash
     source /opt/jhinno/unischeduler/etc/profile.unischeduler
     jsub -q gpu -gpgpu 1 -n 8 -J pxd_fluid_v030 -o run.out -e run.err bash benchmarks/run_gpu_v030.sh
     ```
   - Ensure timing runs execute on a single dedicated `jsub` job without self-overlapping jobs on the same GPU.

---

### 3. Technical Deliverables (`src/pxd_fluid_world/`)

1. **`cfdbench.py` & `geometry.py` (Real `cylinder` & `dam` Obstacle Masks + Boundary Trace Extraction)**:
   - Inspect real `dam` and `cylinder` `case.json`, `u.npy`, `v.npy` files from `chen-yingfa/CFDBench`!
   - Verify exact coordinate conventions and obstacle mask reconstruction for `cylinder` (`x_min`, `x_max`, `y_min`, `y_max`, `center_x`, `center_y`, `radius` + interior zero-speed cross-check) and `dam` (`dam_pos`, `dam_height`, `dam_width` or rectangular solid block mask + interior zero-speed cross-check).
   - Provide helper `extract_mac_boundary_flux(u_collocated, grid)` so models can optionally read the true instantaneous boundary profile from the conditioning frame while enforcing exact global mass compatibility (`closed_regions` zero net flux; open-channel outflow balance).

2. **`world_model.py` (`PxDFluidWorldModelV3` & Matched `V3` Baselines)**:
   - Implement `FluxCalibratedBC`: combines observed initial/current boundary velocity traces with `ConditionEncoder` operating parameters `(u_bc, rho, mu, Re, lx, ly)` to predict physically consistent, smoothly ramping boundary fluxes (`use_observed_bc_trace: bool = True`).
   - Implement `PxDFluidWorldModelV3(latent_channels=48, ...)`:
     - Deeper/wider FiLM-conditioned multi-scale U-Net + 2D Fourier spectral mixing + distance-to-obstacle/wall geometry encoding + CFL-substepped skew-symmetric advection & nonnegative SGS eddy viscosity + `MaskedEllipticSCF(grid, preconditioner="multigrid")` with `XLSCFState` auxiliary pressure warm-start.
   - Implement fair, parameter-matched baselines with the **exact same boundary-trace conditioning and training curriculum**:
     - `UnconstrainedFluidBaselineV3` (identical architecture & boundary trace, `PxD-SCF` projection disabled);
     - `FNO2dFluidBaselineV3` (capacity-matched ~350k–500k parameter conditioned 2D FNO baseline with boundary enforcement, projection disabled).

3. **`inverse_sensors.py` ($4{,}096$-D Free-Form Pixel-Wise Obstacle Tomography)**:
   - Implement `FreeformTomographyConfig`, `FreeformTomographyResult`, and `invert_freeform_obstacle_field(...)`:
     - Optimizes full spatial permeability logits $\boldsymbol{\theta} \in \mathbb{R}^{N_x \times N_y}$ (or masked to an interior interrogation window / full fluid interior, supporting full $N_x \times N_y = 4{,}096$ active parameters!) via Adam + L-BFGS (or Adam with cosine lr) through `obstacle_rollout` and `MaskedEllipticSCF` variable-$\alpha$ Sternheimer implicit adjoint.
     - Objective:
       $$\mathcal{L}(\boldsymbol{\theta}) = \mathcal{L}_{\mathrm{probes}}(\mathbf{u}(\boldsymbol{\theta}), \mathbf{u}_{\mathrm{obs}}) + \lambda_{\mathrm{TV}}\sum_{i,j}\sqrt{(\alpha_{i+1,j}-\alpha_{i,j})^2 + (\alpha_{i,j+1}-\alpha_{i,j})^2 + \epsilon^2} + \lambda_{\mathrm{sparse}}\,\overline{(1 - \alpha)} + \lambda_{\mathrm{bin}}\,\overline{\alpha(1-\alpha)}$$
       (optional continuation / annealing on $\lambda_{\mathrm{bin}}$ in final steps to sharpen solid boundaries cleanly without getting trapped early).
     - Return reconstructed $\hat{\alpha} \in [\alpha_{\min}, 1]^{N_x \times N_y}$, binary obstacle mask $\hat{M}_{\mathrm{obs}} = (\hat{\alpha} < 0.5)$, obstacle IoU & Dice score against ground truth, full-field velocity & vorticity RMSE, rollout count, and wall-clock runtime.
   - Implement `benchmark_adjoint_vs_fd_gradient(grid, num_params_list=(3, 16, 64, 256, 1024, 4096))`:
     - Directly measures per-gradient wall-clock time, peak memory/rollout count, and directional derivative / subset FD agreement between Sternheimer Implicit Adjoint and Batched Central Finite Differences across parameter dimension $P$.

---

### 4. GPU Benchmark Suite & Visual Showcase (`benchmarks/` & `scripts/`)

Create `benchmarks/run_v030_gpu_bench.py` (supporting full GPU execution on `hpc-cluster` and `--fast-cpu` local smoke mode) and `scripts/render_v030_figures.py`:

1. **Experiment 1 — Full 4-Problem Real CFDBench (`cylinder`, `dam`, `tube`, `cavity`) Multi-Condition & OOD Rollouts ($64 \times 64$, 40 steps)**:
   - Train `PxDFluidWorldModelV3`, `UnconstrainedFluidBaselineV3`, and `FNO2dFluidBaselineV3` on GPU across balanced multi-condition training cases from **all 4 problems** (`cylinder`, `dam`, `tube`, `cavity` spanning `bc`, `prop`, `geo`) using multi-step unrolled training (e.g., 1,500–2,400 updates).
   - Evaluate 40-step autoregressive rollouts across **all 4 problems** on held-out:
     - **In-Distribution (`ID`)** cases,
     - **OOD Properties (`OOD prop` — unseen higher $Re$ / lower viscosity)**,
     - **OOD Geometry (`OOD geo` — unseen cylinder size/position, unseen dam geometry, unseen tube/cavity aspect ratios)**.
   - Report per-split and per-problem metrics: **Step-1 NRMSE**, **Step-10 NRMSE**, **Step-40 NRMSE**, **Vorticity RMSE** (critical for `cylinder` vortex street & `dam` shear layer), **Final Energy Spectrum Error**, **Peak Discrete Divergence $\|\nabla\cdot\mathbf{u}\|_\infty$**, **Obstacle/Wall Normal Penetration Speed**, and **ms/frame**.

2. **Experiment 2 — $4{,}096$-D Free-Form Non-Convex & Multi-Body Hidden-Obstacle Tomography ($64 \times 64$)**:
   - Reconstruct two challenging non-circular hidden obstacle fields from sparse noisy sensors ($\sigma = 10^{-3}$):
     - **Shape A**: Non-convex **L-shaped / crescent bluff body**;
     - **Shape B**: **Twin staggered obstacles**;
   - Report Obstacle **IoU**, **Dice coefficient**, **Wake Velocity RMSE**, **Wake Vorticity RMSE**, number of adjoint iterations, and total GPU runtime.

3. **Experiment 3 — Adjoint vs. Batched Finite-Difference Scaling Law ($P = 3 \to 4{,}096$)**:
   - Measure actual GPU single-gradient evaluation time (ms) and forward/backward rollout count for $P \in \{3, 16, 64, 256, 1024, 4096\}$ (for $P = 1024, 4096$, batch FD in safe GPU mini-batches so CUDA doesn't OOM, measuring exact wall-clock time for all $2P+1$ perturbations!), and verify numerical gradient agreement on random coordinates to $< 10^{-6}$.

4. **Publication-Quality Figures (`outputs/`)**:
   - `outputs/v030_four_problem_cfdbench.png`: Multi-row visual showcase across `cylinder` (Karman vortex street vorticity), `dam` (step separation speed/vorticity), `tube`, and `cavity` on held-out OOD cases (`Reference` vs `PxD V3` vs `No SCF` vs `FNO2d`) + 1-to-40 step NRMSE curves & divergence comparison.
   - `outputs/v030_freeform_4096d_tomography.png`: $4{,}096$-pixel free-form tomography on both the non-convex L/crescent body and twin staggered obstacles (`Ground-Truth Obstacle & Wake` vs `Sparse Probe Layout & Blank Init` vs `Sternheimer 4,096-D Reconstructed Permeability & Wake` + IoU/loss convergence).
   - `outputs/v030_adjoint_vs_fd_scaling.png`: Log–log scaling plot of measured GPU gradient time (ms) and trajectory evaluations vs parameter dimension $P \in [3, 4096]$ showing flat $O(1)$ Sternheimer adjoint scaling vs linear $O(P)$ finite-difference explosion (crossing point & $>100\times$ speedup annotated).

---

### 5. Final Verification Checklist

1. Sync `benchmarks/v030_gpu_benchmark.json` and `outputs/v030_*.png` back to `G:\antigravity\PxD-Fluid-World`. Keep `data/` and large `.pt` checkpoints gitignored.
2. Add comprehensive unit tests in `tests/test_v030_upgrades.py` verifying:
   - Real/mock `cylinder` and `dam` mask & boundary parsing + `FluxCalibratedBC` mass-flux conservation;
   - `PxDFluidWorldModelV3`, `UnconstrainedFluidBaselineV3`, `FNO2dFluidBaselineV3` forward/backward pass and machine-precision divergence $< 10^{-10}$ (`float64`) on obstacle grids (`cylinder` & `dam`);
   - $N_x \times N_y$ pixel-wise `invert_freeform_obstacle_field` exact Sternheimer gradient match against central finite differences (`rel_err < 1e-5` in `float64`) and fast CPU free-form recovery smoke test.
3. Run locally with `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`:
   - `pytest -q` (100% pass, 0 skipped, 0 failures, fast `< 30 s` on CPU)
   - `ruff check src tests scripts benchmarks` (0 errors)
4. Update `README.md` cleanly with `v0.3.0` results, honest scientific analysis (zero fabricated numbers, exact hardware/hyperparameters/caveats documented), and embedded `v030_*.png` figures.
5. Make a clean git commit on `main` in `G:\antigravity\PxD-Fluid-World` (do not push).
