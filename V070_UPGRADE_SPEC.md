# V070_UPGRADE_SPEC.md · `pxd_fluid_world` (`v0.7.0`)

## Going Large-Scale 3D: Million-Cell Pure Latent-Space Turbulence World Model (`PxD-3D-LWM`) for 3D HIT ($128^3 = 2.10\text{M}$ Cells) & 3D Turbulent Channel Flow ($\ge 1.5\text{M}$ Cells) with Hard Experimental/DNS Pass–Fail Validation on `hpclogin` L40 GPU

### 1. Mission & Scientific Motivation

In `v0.1.0–v0.6.0`, all benchmarks operated on small 2D laminar/transitional grids (`4k–33k` cells) where physical-space GPU solves take only milliseconds, leaving limited headroom for latent-space compression.

In **`v0.7.0`**, scale `pxd_fluid_world` to **true 3D million-cell turbulence** (`1.5M–2.1M` cells) and build a **true Pure Latent-Space Continuous Rollout World Model (`PxD-3D-LWM`)** that compresses 3D volumes by **$64\times$** ($128^3 \to 32^3 \times C$), rolls out **100–200 macro-steps entirely inside the $32^3$ latent space without intermediate decoding**, enforces **3D latent incompressibility + nonnegative subgrid-scale (SGS) dissipation**, and is judged strictly by **unambiguous, falsifiable Pass/Fail physical criteria against real experimental & gold-standard DNS turbulence laws** (zero hand-waving!):

1. **System A — 3D Homogeneous Isotropic Turbulence (3D HIT, $128^3 = 2{,}097{,}152$ cells)**:
   - **Ground Truth**: Self-contained, GPU-accelerated **3/2-dealiased 3D Pseudo-Spectral Navier–Stokes DNS** (`src/pxd_fluid_world/turb3d/dns_hit3d.py`, exact spectral Leray projection $\nabla\cdot\mathbf{u} = 0$ to machine precision).
   - **Experimental Benchmark**: **Comte-Bellot & Corrsin (1971, *J. Fluid Mech.* 48, 273) wind-tunnel grid-turbulence experiment** ($U_0 t/M = 42 \to 98 \to 171$ decaying 3D energy spectra $E(k, t)$ and kinetic energy decay $K(t)$) + **Forced Stationary 3D HIT** sustaining a clean **$k^{-5/3}$ Kolmogorov inertial cascade** over multiple eddy-turnover times!
2. **System B — 3D Wall-Bounded Turbulent Channel Flow ($Re_\tau \approx 180$, $N_x \times N_y \times N_z = 128 \times 96 \times 128 = 1{,}572{,}864$ cells)**:
   - **Ground Truth**: Self-contained, GPU-accelerated **3D Pseudo-Spectral ($x,z$ FFT) + Wall-Stretched Finite-Volume ($y$) Incompressible DNS** (`src/pxd_fluid_world/turb3d/dns_channel3d.py`, exact 2D-FFT + tridiagonal-$y$ pressure projection, exact no-slip walls at $y = \pm \delta$, constant mean pressure gradient driving $Re_\tau = u_\tau \delta / \nu = 180$).
   - **Experimental / Gold-Standard DNS Benchmarks**:
     - Classic viscous sublayer $u^+ = y^+$ and logarithmic wall law $u^+ = \frac{1}{\kappa}\ln y^+ + B$ ($\kappa \approx 0.41, B \approx 5.2$);
     - **Moser, Kim & Mansour (1999, *Phys. Fluids* 11, 943)** / **Kim, Moin & Moser (1987, *JFM* 177, 133)** & LDV/PIV experimental channel profiles at $Re_\tau = 180$: mean velocity $u^+(y^+)$, skin friction $C_f$, and all four Reynolds stress profiles ($u_{\mathrm{rms}}^+, v_{\mathrm{rms}}^+, w_{\mathrm{rms}}^+, -\overline{u'v'}^+$ with characteristic near-wall $u_{\mathrm{rms}}^+$ peak near $y^+ \approx 15$!).
   - *(Note: External JHTDB cutout endpoints currently return HTTP 503/500 from this network; generating exact 3D GPU DNS directly on the L40 avoids all external network flakiness while giving exact matched-hardware L40 GPU speedup ratios!)*

---

### 2. Core Architecture (`src/pxd_fluid_world/turb3d/`)

Create a clean, self-contained subpackage `src/pxd_fluid_world/turb3d/`:

1. **`dns_hit3d.py` — 3D Dealiased Pseudo-Spectral HIT DNS**:
   - Triply periodic $[0, 2\pi)^3$, $128^3$ (or configurable $N^3$), exact 3/2-or-2/3 dealiasing mask, exact spectral Leray projection $\hat{\mathbf{P}}(\mathbf{k}) = \mathbf{I} - \frac{\mathbf{k}\mathbf{k}^\top}{|\mathbf{k}|^2}$, exact integrating-factor / Crank–Nicolson viscous step + RK3/RK4 nonlinear advection.
   - Includes **Comte-Bellot & Corrsin (1971) experimental spectrum anchors** (tabulated $k$ vs $E(k)$ at $U_0 t/M = 42, 98, 171$ in dimensionless units) so decaying 3D HIT can be initialized directly to the CBC $t_1$ spectrum and validated at $t_2$ and $t_3$!
   - Built-in diagnostics: 3D shell-averaged energy spectrum $E(k)$, inertial-range power-law slope $\alpha$, kinetic energy $K(t)$, enstrophy $\Omega(t)$, dissipation $\epsilon(t)$, Taylor microscale Reynolds number $Re_\lambda$, and 3D divergence $\|\nabla\cdot\mathbf{u}\|_\infty$.

2. **`dns_channel3d.py` — 3D Wall-Bounded Turbulent Channel DNS ($Re_\tau = 180$)**:
   - Periodic $x \in [0, L_x)$ ($L_x = 4\pi\delta$ or $2\pi\delta$), periodic $z \in [0, L_z)$ ($L_z = 2\pi\delta$ or $\pi\delta$), wall-clustered stretched finite-volume grid in $y \in [-\delta, +\delta]$ ($y^+_{\min} < 1$ at the wall so the viscous sublayer is strictly resolved!).
   - Exact 3D pressure projection via 2D `rfftn` in $(x, z)$ + batched tridiagonal/LU solve in $y$ (exact generalization of `WallGrid` to 3D, guaranteeing $\|\nabla\cdot\mathbf{u}\|_\infty < 10^{-11}$ in `float64` / $< 10^{-5}$ in `float32`!).
   - Semi-implicit Crank–Nicolson wall-normal viscous diffusion (removing the tiny $\Delta y_{\min}^2$ diffusive stiffness!) + RK3/AB2 explicit advection & horizontal diffusion.
   - Includes **Moser–Kim–Mansour (1999) $Re_\tau = 180$ reference anchors** ($y^+$, $u^+$, $u_{\mathrm{rms}}^+$, $v_{\mathrm{rms}}^+$, $w_{\mathrm{rms}}^+$, $-\overline{u'v'}^+$) and automatic wall-unit diagnostic evaluator (`compute_channel_statistics`).

3. **`latent_world_3d.py` — True Pure-Latent Continuous 3D World Model (`PxD3DLatentWorldModel`)**:
   - **Volumetric 64× Encoder / Decoder**:
     - `Hit3DLatentAutoencoder`: Maps $3 \times 128^3 \to C \times 32^3$ (e.g., $C = 12$ or $16$: 3 physical coarse divergence-free velocity channels $\mathbf{z}_u$ via exact spectral/box filtering + $C-3$ learned subgrid latent channels $\mathbf{z}_s$ via strided 3D conv/residual encoder; symmetric 3D upsampling + spectral residual decoder).
     - `Channel3DLatentAutoencoder`: Maps $3 \times 128 \times 96 \times 128 \to C \times 32 \times 32 \times 32$ (preserving wall-clustered $y$-grid coordinates and exact no-slip wall boundary traces!).
   - **Pure-Latent Continuous Multi-Step Dynamics (`step_latent` & `rollout_latent`)**:
     - **ZERO intermediate decoding during rollout!** Given $\mathbf{z}_0 = \mathcal{E}(\mathbf{u}_0)$, advances $\mathbf{z}_0 \to \mathbf{z}_1 \to \dots \to \mathbf{z}_K$ purely on the $32^3$ latent grid at macro-timestep $\Delta\tau = m\,\Delta t_{\mathrm{DNS}}$ ($m \ge 8$):
       1. Explicit 3D coarse advection + vortex stretching on $\mathbf{z}_u$ + learned **subgrid-scale (SGS) latent closure** (3D FNO/spectral + local residual network conditioned on $Re / \nu$ predicting SGS stress + **nonnegative eddy-viscosity dissipation** $\nu_{\mathrm{SGS},\theta}(\mathbf{z}) \ge 0$ to guarantee energy stability without over-damping the inertial range!);
       2. **Exact 3D Latent `PxD-SCF` Divergence-Free Projection** on $\mathbf{z}_u$ (3D FFT Leray projection for HIT; 2D FFT-$(x,z)$ + tridiagonal-$y$ for Channel) — costing **$< 0.5\ \mathrm{ms}$** on L40 GPU!
     - Decodes $\hat{\mathbf{u}}_{t_j} = \mathcal{D}(\mathbf{z}_{t_j})$ ONLY at requested output frames (with final exact 3D physical divergence-free projection).
   - **Parameter-Matched Unconstrained 3D Latent Baseline (`Unconstrained3DLatentBaseline`)**:
     - Identical $64\times$ 3D encoder/decoder and latent neural network, **WITHOUT** 3D latent `PxD-SCF` divergence-free projection and **WITHOUT** nonnegative SGS dissipation structure — providing a direct head-to-head proof of why physical latent constraints are essential for long-horizon 3D turbulence!

---

### 3. Hard Pass/Fail Validation Protocol & L40 GPU Benchmark (`benchmarks/run_v070_gpu_bench.py`)

Execute on a **single dedicated, uncontended NVIDIA L40 GPU** via `jsub -q gpu -gpgpu 1 -n 8` under `/public/home/xin.chen/running/PxD_Fluid_World_v070/` using `/public/home/xin.chen/apps/mlip-gpu-env/bin/python` (strictly NO compute on login nodes; verify zero competing GPU PIDs via `nvidia-smi` sampling throughout the job!).

#### Experiment 1 — 3D HIT ($128^3 = 2.10\text{M}$ cells): Forced Stationary $k^{-5/3}$ & Comte-Bellot–Corrsin (1971) Wind-Tunnel Decay
- Generate $128^3$ 3D DNS trajectories on L40 GPU (both forced stationary HIT across multiple eddy-turnover times AND CBC wind-tunnel decay $U_0 t/M = 42 \to 98 \to 171$);
- Train `PxD3DLatentWorldModel` and `Unconstrained3DLatentBaseline` on the training segment, then run **long-horizon pure-latent continuous rollouts (100–200 macro-steps, zero intermediate decode)** on held-out test trajectories;
- **Hard Pass/Fail Scorecard**:
  1. **Kolmogorov Inertial Slope $\alpha$** ($E(k) \propto k^{-\alpha}$): **PASS if $|\alpha_{\mathrm{PxD}} - \alpha_{\mathrm{DNS}}| \le 0.15$** (and $|\alpha_{\mathrm{PxD}} - 5/3| \le 0.20$);
  2. **CBC Wind-Tunnel Kinetic Energy Decay $K(t_2), K(t_3)$**: **PASS if relative error vs CBC/DNS $\le 8\%$**;
  3. **3D Incompressibility & Rollout Stability**: **PASS if zero NaN/blow-up over full rollout AND peak divergence $< 10^{-5}$ (`float32`) / $< 10^{-11}$ (`float64`)**;
  4. **End-to-End L40 Wall-Clock Speedup** (DNS time vs `encode + pure-latent rollout + decode` time on the exact same L40 GPU): **PASS if $\ge 25\times$** (target $50\times\text{–}200\times$)!

#### Experiment 2 — 3D Turbulent Channel Flow ($Re_\tau \approx 180$, $128 \times 96 \times 128 = 1.57\text{M}$ cells)
- Spin up a genuinely turbulent 3D channel flow on L40 GPU (verified first by checking that our own 3D Channel DNS matches Moser–Kim–Mansour 1999 $u^+(y^+)$ and $Re_\tau = 180$ before training — **never train on laminarized channel flow!**);
- Train `PxD3DLatentWorldModel` and `Unconstrained3DLatentBaseline` on the training window, then perform a **long pure-latent continuous rollout** ($\ge 100$ macro-steps spanning multiple convective/eddy-turnover times) and compute time- & plane-averaged wall-bounded turbulence statistics;
- **Hard Pass/Fail Scorecard**:
  1. **Mean Velocity Wall Law $u^+(y^+)$**: **PASS if relative $L_2$ error vs DNS/MKM $\le 5\%$**;
  2. **Skin Friction $C_f$ / $Re_\tau$**: **PASS if relative error $\le 5\%$**;
  3. **Near-Wall Streamwise Stress Peak $u_{\mathrm{rms},\max}^+$**: **PASS if peak $y^+ \in [11, 20]$ AND peak amplitude error $\le 12\%$**;
  4. **End-to-End L40 Wall-Clock Speedup vs 3D Channel DNS**: **PASS if $\ge 20\times$** (target $30\times\text{–}100\times$)!

*(Honesty rule: If any metric FAILS its Pass/Fail threshold, report **`FAIL`** transparently in the JSON, figure scorecard, and README — NEVER soften thresholds retroactively or hide a failed metric!)*

---

### 4. Figures, Tests & Final Verification

1. **Unit Tests (`tests/test_v070_turb3d.py`)**:
   - Fast CPU tests (`16^3` / `16×16×16`) verifying:
     - 3D HIT spectral DNS exact divergence `< 1e-12` (`float64`) and Taylor–Green vortex analytical kinetic energy dissipation rate $-\frac{dK}{dt} = 2\nu\Omega$;
     - 3D Channel DNS exact divergence `< 1e-12` (`float64`), exact parabolic Poiseuille laminar analytical solution ($u(y) = \frac{1}{2\nu}|\frac{dp}{dx}|(\delta^2 - y^2)$ to `< 1e-3`), and no-slip walls;
     - `PxD3DLatentWorldModel` pure-latent continuous multi-step rollout (verifying ZERO intermediate decode calls, exact 3D latent divergence `< 1e-11`, and finite backward gradients);
     - `Unconstrained3DLatentBaseline` forward/backward smoke test.
2. **Three 600 DPI Publication-Quality Figures (`scripts/render_v070_figures.py` -> `outputs/`)**:
   - `outputs/v070_hit3d_cbc_spectrum_and_speedup.png`: $128^3$ (2.10M-cell) 3D HIT vorticity slices (`DNS` vs `PxD-3D-LWM` vs `Unconstrained`) + Comte-Bellot–Corrsin experimental energy spectrum $E(k)$ with $k^{-5/3}$ slope + $K(t)$ decay & L40 speedup comparison;
   - `outputs/v070_channel3d_wall_law_and_reynolds.png`: 3D Turbulent Channel ($1.57\text{M}$-cell) $u^+(y^+)$ vs $u^+=y^+$, log-law, and Moser–Kim–Mansour (1999) + all 4 Reynolds stress profiles ($u_{\mathrm{rms}}^+, v_{\mathrm{rms}}^+, w_{\mathrm{rms}}^+, -\overline{u'v'}^+$) + near-wall 3D streak slices;
   - `outputs/v070_3d_pass_fail_scorecard.png`: Unambiguous **PASS / FAIL** quantitative scorecard table + exact L40 GPU wall-clock speedup breakdown (DNS vs `encode / pure-latent rollout / decode`).
3. **Final Local Verification**:
   - Keep all **161** existing `v0.1.0–v0.6.0` tests passing 100% + all new `v0.7.0` tests passing with `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`;
   - `ruff check src tests scripts benchmarks` → 0 errors;
   - Sync `benchmarks/v070_gpu_benchmark.json` and `outputs/v070_*.png`;
   - Archive `v0.6.0` README to `V060_RESULTS.md`, update `README.md` with honest `v0.7.0` 3D million-cell results, Pass/Fail scorecard, and exact L40 wall-clock times;
   - Bump package version to `0.7.0`, keep large checkpoints/data gitignored, and make a clean git commit on `main` in `G:\antigravity\PxD-Fluid-World` (do not push; I will verify and push after).
