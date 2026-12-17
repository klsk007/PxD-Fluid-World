# V060_UPGRADE_SPEC.md · `pxd_fluid_world` (`v0.6.0`)

## In-Situ Online Machine-Learned Initial Guess with Residual Safeguard for Large-CFL Implicit Incompressible Solvers & Dual Forward–Adjoint 4D-Var Acceleration on `hpclogin` L40 GPU

### 1. Mission & Scientific Motivation

Inspired by and extending **`arXiv:2612.23395`** (*In situ machine-learned initial guess for accelerating transient incompressible flow solvers*, Madiega et al., Dec 2026), upgrade `pxd_fluid_world` in `G:\antigravity\PxD-Fluid-World` from `v0.5.0` to **`v0.6.0`** with **zero-accuracy-loss in-situ online ML acceleration** of both:
1. **Large-CFL ($\text{CFL} \in [1, 10]$) Implicit Transient Incompressible Flow Solvers** (2D cylinder vortex shedding across $Re \in [50, 150]$ and non-stationary inflows $U_{\mathrm{in}}(t)$), and
2. **Dual Forward + Sternheimer Adjoint 4D-Var Inverse Optimization** (accelerating both forward and adjoint solves across optimization iterations with machine-tight gradient fidelity).

Core scientific advantages of this paradigm:
- **Zero Offline Training Datasets / Zero Precursor Simulations**: The lightweight local stencil neural network is trained **strictly in situ (online)** from the solver's own converged states during the simulation.
- **Exact Converged Solution Guarantee**: A **residual-based safeguard** accepts the ML initial guess $(\mathbf{u}_{\mathrm{ML}}^{(0)}, p_{\mathrm{ML}}^{(0)})$ **only** when initial coupled momentum and continuity residuals do not degrade beyond prescribed thresholds; the outer implicit loop then converges to the exact same PDE tolerance as the baseline (`max |u_ML - u_base| < 1e-6`, divergence $< 10^{-11}$).
- **Honest Net-Speedup Accounting**: Following `arXiv:2612.23395`, strictly report **all three** metrics on an exclusive NVIDIA L40 GPU:
  1. **Classical Speedup** (solver-only time ratio);
  2. **Effective Speedup** (total wall-clock ratio **including 100% of ML inference, online training, ring buffer, and residual safeguard overhead**);
  3. **Training Amortization** (timesteps & vortex-shedding cycles needed for cumulative wall-clock time to break even against `Warm-1` baseline).

---

### 2. Technical Deliverables (`src/pxd_fluid_world/`)

1. **`src/pxd_fluid_world/implicit_pimple.py` — Large-CFL Implicit Coupled Pressure–Velocity MAC Solver**:
   - `ImplicitPIMPLEConfig`, `ImplicitStepDiagnostics`, `ImplicitPIMPLESolver`:
   - Solves transient 2D incompressible Navier–Stokes at large Courant numbers ($\text{CFL} \in [1, 10]$) using implicit time stepping (**BDF2** after first BDF1 startup step, or **Crank–Nicolson / Backward Euler**) with a coupled **outer Picard / PIMPLE pressure–velocity iteration loop** on `MaskedMACGrid`:
     - At outer iteration $k = 0, 1, \dots, K_{\max}-1$:
       1. Compute coupled nonlinear momentum residual $\mathbf{r}_{\mathrm{mom}}(\mathbf{u}^{(k)}, p^{(k)})$ and continuity residual $r_{\mathrm{cont}}(\mathbf{u}^{(k)}) = \|\nabla\cdot\mathbf{u}^{(k)}\|_\infty$; if both meet tolerances (`mom_tol`, `cont_tol`), converge and exit;
       2. Assemble/apply the linearized implicit momentum operator $\left(\frac{c_0}{\Delta t} I + \mathcal{A}(\mathbf{u}^{(k)}) - \nu\nabla^2\right) \mathbf{u}^* = \mathbf{b}(\mathbf{u}^n, \mathbf{u}^{n-1}, p^{(k)})$ (matrix-free or diagonally/RB-preconditioned inner Krylov / BiCGSTAB / GMRES / damped-fixed-point solve on MAC faces — strictly stable at $\text{CFL} = 10$!);
       3. Enforce exact discrete incompressibility via our cached adaptive multi-level Multigrid **`MaskedEllipticSCF`** pressure correction ($\nabla\cdot\mathbf{u}^{(k+1)} = 0$ to $< 10^{-11}$ in `float64`) and update $(\mathbf{u}^{(k+1)}, p^{(k+1)})$ with optional under-relaxation;
   - **Critical Invariant**: Because MAC staggered faces satisfy exact discrete compatibility, face fluxes are projected consistently with zero Rhie–Chow checkerboard artifacts. Every initial-guess strategy (`prev`, `linear`, `xl`, `insitu_ml`, `oracle`) MUST converge to the **identical discrete solution** within solver tolerance!
   - Also expose a clean `evaluate_residuals(u_mac, p, rhs_hist, dt, cond, grid)` method used by the residual safeguard.

2. **`src/pxd_fluid_world/insitu_predictor.py` — In-Situ Online Cell-Level Neural Predictor, Residual Safeguard & Dual Forward–Adjoint Accelerator**:
   - `InSituPredictorConfig`, `InSituStepRecord`, `InSituVelocityPressurePredictor`:
     - Ultra-lightweight local stencil convolutional network (e.g., 2–3 layers of $3\times 3$ / $1\times 1$ convs with 16–32 channels, $< 15{,}000$ parameters, running in `float32` on GPU in `< 0.3 ms` per inference!) operating on normalized local temporal history features:
       $(\mathbf{u}^n, \mathbf{u}^n - \mathbf{u}^{n-1}, \mathbf{u}^{n-1} - \mathbf{u}^{n-2}, p^n - p^{n-1}, \text{fluid\_mask}, \text{inflow\_delta})$
       to predict cell-centered / MAC increments $(\Delta \mathbf{u}^{(0)}, \Delta p^{(0)})$.
     - **Consistent Flux Initialization**: Immediately enforce boundary conditions and optionally apply a fast divergence-consistent flux initialization so the predicted velocity enters the outer loop cleanly.
     - **Residual Safeguard (`ResidualSafeguard`)**:
       - Evaluates actual coupled continuity + momentum residuals of `ml_guess` vs `prev_guess` (and optionally `xl_guess`);
       - Accepts `ml_guess` **only if** `r_mom(ml) <= accept_ratio * r_mom(prev)` (default `accept_ratio = 0.98` or `1.0`) AND `r_cont(ml) <= cont_ratio * max(r_cont(prev), cont_floor)` AND all values are finite;
       - Falls back transparently to `prev_guess` (or `xl_guess`) whenever rejected, guaranteeing **zero destabilization**!
     - **In-Situ Online Training & Sliding Ring Buffer**:
       - Collects converged `(features, true_delta_u, true_delta_p)` tuples into a bounded ring buffer (e.g., capacity 32–64 recent steps) with zero offline data;
       - Performs lightweight online Adam updates (e.g., after warmup of `warmup_steps=6–10`, 1–4 micro-steps per converged timestep or adaptive training triggered when acceptance drops / residual ratio spikes during non-stationary inflow shifts!).
       - Explicitly times `infer_ms`, `safeguard_ms`, and `train_ms` separately using CUDA synchronization so **Effective Speedup** is 100% honest!
   - **Dual Forward + Adjoint In-Situ Accelerator (`DualInSituAdjointAccelerator`)**:
     - Wraps iterative 4D-Var optimization (e.g. obstacle tomography / condition inversion) to predict warm-start initial pressure impulses for **BOTH** forward `MaskedEllipticSCF` solves AND Sternheimer backward adjoint solves across consecutive optimization iterations $\boldsymbol{\theta}^{(m)} \to \boldsymbol{\theta}^{(m+1)}$ using a tiny online predictor + residual safeguard (`r(p_pred) <= r(p_prev)`).
     - Guarantees exact gradient fidelity ($\|g_{\text{insitu}} - g_{\text{cold}}\|_2 / \|g_{\text{cold}}\|_2 < 10^{-8}$) while measuring true net wall-clock speedup including predictor overhead!

---

### 3. GPU Benchmark Suite on `hpclogin` L40 (`benchmarks/run_v060_gpu_bench.py`)

Execute all three experiments sequentially on a **single dedicated, uncontended NVIDIA L40 GPU** via `jsub -q gpu -gpgpu 1 -n 8` under `/public/home/xin.chen/running/PxD_Fluid_World_v060/` using `/public/home/xin.chen/apps/mlip-gpu-env/bin/python` (strictly NO compute on login nodes; verify zero competing GPU PIDs via `nvidia-smi` sampling throughout the job!).

1. **Experiment 1 — 2D Cylinder Vortex Shedding across $\text{CFL} \in \{1, 3, 5, 10\}$ and $Re \in \{50, 100, 150\}$ ($128 \times 64$ and $256 \times 128$)**:
   - First spin up (or run directly from developed shedding state) a genuine periodic 2D Karman vortex street behind a cylinder (measuring exact Strouhal period $T_{\mathrm{shed}}$ in timesteps so amortization can be reported in **vortex-shedding cycles**!).
   - Compare **5 initial-guess strategies** on identical trajectories (e.g. 120–200 timesteps spanning multiple shedding cycles):
     1. `Prev (Warm-1)` (standard previous converged state);
     2. `Linear Extrapolation` ($2\mathbf{u}^n - \mathbf{u}^{n-1}$);
     3. `XL Extrapolation` (`XLSCFState` time-reversible auxiliary predictor);
     4. **`In-Situ Online ML + Safeguard`** (zero offline data, trained purely online);
     5. `Diagnostic Upper Bound` (oracle initial guess ceiling).
   - Report for every `(grid, Re, CFL)` configuration:
     - Mean outer iterations per step & **outer iteration reduction (%) vs `Prev`**;
     - Safeguard acceptance rate (%);
     - Max converged velocity & pressure discrepancy vs `Prev` (must verify `< 1e-5` / exact solver tol);
     - **Classical Speedup** (solver-only) vs **Effective Speedup** (net end-to-end including all ML inference + online training + safeguard overhead!);
     - **Amortization point** (timesteps and fraction of 1 vortex-shedding cycle to break even!).

2. **Experiment 2 — Non-Stationary Time-Varying Inflow $U_{\mathrm{in}}(t)$ Online Adaptation ($128 \times 64$, $\text{CFL}_{\max} \approx 5$)**:
   - Simulate a 2D cylinder flow whose inflow undergoes a sharp non-stationary regime shift mid-run (e.g., $U_{\mathrm{in}}(t)$ ramps/jumps from $1.0 \to 1.6$ and oscillates sinusoidally, shifting $Re$ from $80 \to 130+$!).
   - Compare:
     1. `Prev (Warm-1)`;
     2. `XL Extrapolation`;
     3. `In-Situ ML (Frozen after initial phase)` (no online adaptation after regime shift);
     4. **`In-Situ ML (Online-Adapting + Safeguard)`** (continuously adapts online during the regime shift).
   - Report outer iterations before/during/after shift, safeguard acceptance rate drop & recovery, exact solution agreement, and net Effective Speedup!

3. **Experiment 3 — Dual Forward + Adjoint In-Situ Acceleration in 4D-Var Inverse Optimization ($64^2$ & $128^2$)**:
   - Run a 40-step 4D-Var obstacle/condition optimization comparing:
     1. `Cold` forward + adjoint pressure solves;
     2. `Prev-Trial Warm-Start` (reusing previous optimization step's converged forward & adjoint pressure impulses);
     3. `XL` trial extrapolation;
     4. **`Dual In-Situ ML + Safeguard`** (online-trained predictor warm-starting both forward and Sternheimer adjoint pressure solves across optimization iterations).
   - Report honestly: forward & adjoint PCG iteration reduction, exact gradient relative error vs `Cold` ($< 10^{-8}$), Classical vs **Effective net wall-clock speedup**, and whether `Prev-Trial Warm-Start` or `Dual In-Situ ML` wins in practice (zero spin — report exact measured numbers!).

---

### 4. Figures, Tests & Verification Checklist

1. **Unit Tests (`tests/test_v060_insitu.py`)**:
   - `ImplicitPIMPLESolver` stability at $\text{CFL} = 5$ and $\text{CFL} = 10$ on a 2D cylinder domain, verifying discrete divergence $< 10^{-11}$ (`float64`) and **identical converged solution** across `prev`, `linear`, `xl`, and `insitu_ml` initial guesses (`max_diff < 1e-6`)!
   - `ResidualSafeguard` unit test verifying that a corrupted/adversarial ML guess is **100% rejected** and falls back cleanly without changing the converged solution;
   - `InSituVelocityPressurePredictor` online ring-buffer training smoke test (zero offline data, loss decreases, acceptance activates);
   - `DualInSituAdjointAccelerator` exact Sternheimer gradient match (`rel_err < 1e-8` vs cold solve).
2. **Three 600 DPI Publication-Quality Figures (`scripts/render_v060_figures.py` -> `outputs/`)**:
   - `outputs/v060_insitu_cfl_re_speedup.png` — Outer iterations vs time, Classical vs Effective Speedup across $\text{CFL} \in \{1, 3, 5, 10\}$ and $Re \in \{50, 100, 150\}$, and cumulative wall-clock time showing training amortization crossover;
   - `outputs/v060_nonstationary_adaptation.png` — Non-stationary $U_{\mathrm{in}}(t)$ regime shift: inflow profile, outer iterations, safeguard acceptance rate, and converged vorticity snapshot match (`Prev` vs `In-Situ Adapting`);
   - `outputs/v060_dual_adjoint_4dvar_speedup.png` — Dual forward + Sternheimer adjoint iteration counts, gradient error, and wall-clock time breakdown across 4D-Var optimization trials.
3. **Final Verification & Local Cleanliness**:
   - Keep all **143** existing `v0.1.0`–`v0.5.0` tests passing 100% + all new `v0.6.0` tests passing with `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`;
   - `ruff check src tests scripts benchmarks` → 0 errors;
   - Sync `benchmarks/v060_gpu_benchmark.json` and `outputs/v060_*.png`;
   - Archive `v0.5.0` README to `V050_RESULTS.md`, update `README.md` with honest measured `v0.6.0` GPU tables, exact hardware/hyperparameters/caveats, and embedded `v060_*.png` figures;
   - Bump package version to `0.6.0`, keep large checkpoints/data gitignored, and make a clean git commit on `main` in `G:\antigravity\PxD-Fluid-World` (do not push; I will verify and push after).
