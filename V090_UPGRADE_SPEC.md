# V090_UPGRADE_SPEC.md · `pxd_fluid_world` (`v0.9.0`)

## Arbitrary 3D Irregular Obstacles & Complex Curved Surfaces in Pure Latent Space (`PxD-3D-Geom-LWM`) + 3D Adaptive Multigrid `MaskedEllipticSCF3D` + 32,768-D 3D Sternheimer Tomography on `hpclogin` L40 GPU

### 1. Mission & Scientific Objectives

Upgrade `pxd_fluid_world` in `G:\antigravity\PxD-Fluid-World` from `v0.8.0` (regular periodic/channel boxes) to **`v0.9.0`**, unifying the entire `PxD-Fluid-World` stack into a **general-geometry 3D Pure Latent-Space Fluid World Model** capable of zero-shot generalization to **arbitrary 3D irregular obstacles and complex curved surfaces** (non-convex bends, genus-1 tori, multi-body arrays, spheres) at **million-cell 3D resolution ($128 \times 96 \times 96 = 1{,}179{,}648$ cells)**!

Core pillars:
1. **3D Variable-Coefficient Adaptive Multigrid Projection & 3D Sternheimer Implicit Adjoint (`elliptic_scf_3d.py`)**:
   - Extend `MaskedEllipticSCF` to **3D staggered MAC grids** `(nx, ny, nz)` with arbitrary 3D fluid/obstacle masks, inflow/outflow boundaries, no-slip side walls, and spatially varying 3D permeability $\alpha(x, y, z) \in [\alpha_{\min}, 1]$!
   - Implement **adaptive 3D geometric V-cycle multigrid** (coarsening down to $\le 8^3 = 512$ cells with dense coarse inverse), **block-checked PCG (`check_interval=4–8`)**, immutable per-trial **`plan = solver.prepare(alpha)`** caching, and **zero-unroll 3D Sternheimer implicit adjoint** (`torch.autograd.Function` differentiating w.r.t. 3D velocity `(u, v, w)`, boundary fluxes, and 3D pixel-wise $\alpha(x, y, z)$!).
2. **3D Arbitrary Curved/Non-Convex SDF Geometry Engine & Million-Cell 3D Obstacle DNS (`geom3d.py`)**:
   - Continuous 3D Signed Distance Function (SDF) builders $\phi(x, y, z)$ converting cleanly to fine sharp masks AND coarse continuous occupancy $\chi$, unit surface normals $\mathbf{n} = \nabla\phi / \|\nabla\phi\|$, and Brinkman permeability $\alpha(\mathbf{r})$:
     - **Training geometries** (randomized 3D primitives & CSG unions: spheres, ellipsoids, finite tilted cylinders, rounded boxes);
     - **Strictly Held-Out Unseen OOD 3D Complex Geometries** (NEVER seen during training):
       1. **OOD-1: 3D Sphere** (canonical 3D bluff body, cross-checked against Clift–Grace–Weber experimental sphere drag law $C_D(Re)$);
       2. **OOD-2: 3D Non-Convex Curved L-Elbow Bluff Body**;
       3. **OOD-3: 3D Genus-1 Curved Torus / Ring** (multiply connected 3D surface — flow passes BOTH *around* and *through* the central hole!);
       4. **OOD-4: 3D Staggered Multi-Body Array** (two staggered curved bodies producing interfering 3D wakes).
   - **`Obstacle3DDNS`**: GPU-accelerated 3D incompressible MAC solver (2nd-order conservative MUSCL advection + cached 3D adaptive Multigrid `MaskedEllipticSCF3D`) running smoothly up to **$128 \times 96 \times 96 = 1.18\text{M}$ cells** on a single 46 GB L40 GPU!
3. **Pure-Latent 3D Arbitrary-Geometry World Model (`geom_latent_world_3d.py`)**:
   - **64× Volumetric Compression**: Encodes fine 3D flow ($128 \times 96 \times 96 = 1.18\text{M}$ cells) + 3D SDF geometry ONCE into coarse 3D latent space ($32 \times 24 \times 24 \times C$, **$64\times$ volumetric compression**, **ZERO intermediate decoding during rollout!**).
   - **Pure-Latent Continuous Multi-Step Rollout ($\mathbf{z}_0 \to \mathbf{z}_1 \to \dots \to \mathbf{z}_K$)**:
     - First 3 channels (`z[:, :3]`) hold the coarse 3D divergence-free velocity core; remaining $C-3$ channels hold learned 3D subgrid + geometry memory conditioned on coarse 3D SDF $\phi_c$, occupancy $\chi_c$, surface normals $\mathbf{n}_c$, and $(U_{\mathrm{in}}, \nu, Re)$;
     - Every latent macro-step applies coarse 3D transport + Brinkman drag + geometry-aware 3D conv/spectral SGS closure + nonnegative dissipation + **cached 3D `MaskedEllipticSCF3D` variable-$\alpha$ projection** (`plan = solver.prepare(alpha_c)` built once per geometry!), enforcing machine-precision 3D incompressibility ($< 10^{-11}$ in `float64`) and zero solid penetration on ANY unseen 3D curved surface!
   - **Parameter-Matched Unconstrained 3D Geometry Baseline (`Unconstrained3DGeomBaseline`)**:
     - Identical 64× encoder/decoder, identical SDF/normal geometry conditioning, identical training budget & losses, **WITHOUT** 3D latent `MaskedEllipticSCF3D` projection and nonnegative SGS dissipation safeguard.
4. **3D $32{,}768$-Parameter Free-Form Hidden 3D Obstacle Tomography (`invert_freeform_3d_obstacle`)**:
   - Extend `invert_freeform_obstacle_field` to **3D** using `MaskedEllipticSCF3D`'s zero-unroll 3D Sternheimer implicit adjoint on a **$32^3 = 32{,}768$-voxel permeability field** ($\boldsymbol{\theta} \in \mathbb{R}^{32 \times 32 \times 32}$), recovering a hidden 3D curved obstacle (e.g., 3D sphere or 3D curved L-body) from sparse noisy 3D velocity probes!

---

### 2. GPU Benchmark Suite on `hpclogin` L40 (`benchmarks/run_v090_gpu_bench.py`)

Execute on a **single dedicated, uncontended NVIDIA L40 GPU** via `jsub -q gpu -gpgpu "1 gmem=45500" -n 8 -J pxd_v090 -o gpu.out -e gpu.err bash benchmarks/run_gpu_v090.sh` under `/public/home/xin.chen/running/PxD_Fluid_World_v090/` using `/public/home/xin.chen/apps/mlip-gpu-env/bin/python` (strictly NO compute on login nodes; monitor GPU exclusivity via `nvidia-smi` throughout the job!).

1. **Experiment 1 — `MaskedEllipticSCF3D` 3D Multigrid Scaling & 3D Sternheimer Gradient Verification**:
   - Benchmark 3D Cold Jacobi vs **3D Adaptive Multigrid (`prepare(alpha)` cached)** on $32^3$, $64^3$, and $128 \times 96 \times 96$ (1.18M cells) with curved 3D torus and L-elbow masks (uniform & 100:1 variable $\alpha$), reporting PCG iterations, ms/solve, speedup, peak 3D divergence ($< 10^{-11}$), and 3D Sternheimer gradient relative error vs central FD (`< 1e-6`).
2. **Experiment 2 — Zero-Shot OOD 3D Complex-Geometry Pure-Latent Rollout ($128 \times 96 \times 96 = 1.18\text{M}$ Cells)**:
   - Generate diverse randomized 3D primitive/union training trajectories on L40 GPU;
   - Train `PxD3DGeomLatentWorldModel` and parameter-matched `Unconstrained3DGeomBaseline` under identical budgets and losses;
   - Evaluate **ZERO-SHOT OOD** on all **4 unseen complex 3D geometries** (**3D Sphere**, **3D Curved L-Elbow**, **3D Genus-1 Torus**, **3D Staggered Multi-Body Array**) over 40–60 uninterrupted pure-latent macro-steps (ZERO intermediate decode!):
   - **Hard Quantitative Scorecard (reported honestly without softening!)**:
     - **Metric A**: Peak 3D latent & decoded divergence $< 10^{-11}$ (`float64`) on ALL 4 unseen OOD 3D geometries;
     - **Metric B**: Solid-interior penetration speed / flux suppression (`PxD` vs `Unconstrained`);
     - **Metric C**: OOD 3D wake velocity NRMSE, vorticity RMSE, and kinetic energy fidelity across all 4 unseen geometries (`PxD` vs `Unconstrained`, plus Sphere drag/wake comparison against Clift–Grace–Weber reference);
     - **Metric D**: Synchronized L40 end-to-end wall-clock speedup (`1.18M DNS / (encode + pure-latent rollout + decode)`), target $\ge 20\times$!
3. **Experiment 3 — 3D $32{,}768$-Parameter Free-Form Hidden 3D Obstacle Tomography (Non-Twin $64^3 \to 32^3$)**:
   - Generate sparse noisy 3D velocity probe measurements from a $64^3$ sharp-mask 3D DNS around a hidden 3D curved obstacle (e.g., 3D sphere / 3D L-body);
   - Recover all $32^3 = 32{,}768$ 3D voxel logits from a blank 3D fluid using 3D Sternheimer implicit adjoint + 3D Charbonnier TV regularization;
   - Report 3D volumetric IoU & Dice, 3D wake velocity RMSE, GPU wall-clock time, and verified 3D gradient accuracy vs subset central FD (`< 1e-6`)!

---

### 3. Figures, Tests & Verification Checklist

1. **Unit Tests (`tests/test_v090_geom3d.py`)**:
   - Fast CPU tests (`16^3` / `16×12×12`) verifying:
     - `MaskedEllipticSCF3D` exact 3D divergence `< 1e-11` (`float64`) on 3D sphere, torus, and curved L-elbow masks (constant & variable $\alpha$);
     - `solver.prepare(alpha)` exact equivalence with uncached solve;
     - **3D Sternheimer implicit adjoint gradient check** vs central finite differences (`rel_err < 1e-5` in `float64`) w.r.t. 3D velocity `(u, v, w)` AND 3D pixel-wise $\alpha(x, y, z)$;
     - `PxD3DGeomLatentWorldModel` pure-latent continuous rollout (ZERO intermediate decode, `< 1e-11` latent divergence) & `Unconstrained3DGeomBaseline` smoke test;
     - 3D free-form tomography smoke test on $16^3$.
2. **Three 600 DPI Publication-Quality Figures (`scripts/render_v090_figures.py` -> `outputs/`)**:
   - `outputs/v090_3d_ood_geometries_rollout.png`: All 4 unseen OOD 3D complex geometries (Sphere, Curved L-Elbow, Genus-1 Torus, Staggered Pair) — orthogonal $x$–$y$ & $x$–$z$ vorticity/speed slices (`1.18M DNS` vs `PxD-3D-Geom-LWM` vs `Unconstrained`) + OOD NRMSE, solid-penetration, and divergence comparison!
   - `outputs/v090_3d_multigrid_and_speedup.png`: `MaskedEllipticSCF3D` 3D Jacobi vs 3D Adaptive Multigrid iterations & ms across $32^3 \to 1.18\text{M}$ cells + end-to-end L40 speedup breakdown (`DNS` vs `encode / pure-latent rollout / decode`);
   - `outputs/v090_3d_32768d_tomography.png`: Non-twin $64^3 \to 32^3$ ($32{,}768$-D) 3D free-form obstacle tomography showing orthogonal $x$–$y$, $x$–$z$, $y$–$z$ truth vs reconstructed 3D obstacle slices, sparse 3D probe layout, and 3D IoU/loss convergence.
3. **Final Local Verification & Commit**:
   - Keep all **201** existing `v0.1.0–v0.8.0` tests passing 100% + all new `v0.9.0` tests passing with `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`;
   - `ruff check src tests scripts benchmarks` → 0 errors;
   - Sync `benchmarks/v090_gpu_benchmark.json` and `outputs/v090_*.png`;
   - Archive `v0.8.0` README to `V080_RESULTS.md`, update `README.md` honestly with all measured `v0.9.0` 3D arbitrary-geometry GPU numbers and caveats;
   - Bump version to `0.9.0`, keep checkpoints/data gitignored, and make a clean git commit on `main` (do not push; I will verify and push after).
