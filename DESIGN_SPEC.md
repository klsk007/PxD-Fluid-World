# DESIGN_SPEC.md · `pxd_fluid_world` (`v0.1.0`)

## Macroscopic Multi-Condition Fluid World Model (`PxD-Fluid-World`) for CFDBench

### 1. Mission & Scope

Build a clean, self-contained, production-grade Python package **`pxd_fluid_world`** (`v0.1.0`) in `G:\antigravity\PxD-Fluid-World` that transfers the **PxD Variational SCF + Latent World Model + Sternheimer Implicit Adjoint** paradigm (inspired by `G:\antigravity\MD World Model\src\pxd_md_world\he2_wall_ht\`, read-only reference — **DO NOT modify anything in `G:\antigravity\MD World Model`**) to **macroscopic multi-condition 2D incompressible Navier–Stokes fluid dynamics** targeting **CFDBench** (`chen-yingfa/CFDBench`).

Core objectives:
1. **Strict Multi-Condition Generalization (`bc`, `prop`, `geo`)**:
   - Explicitly condition latent dynamics on operating conditions: boundary conditions (inlet/lid velocity profiles), fluid physical properties (density $\rho$, dynamic viscosity $\mu$, Reynolds number $Re$), and domain geometry (fluid/solid/inlet/outlet masks $M(\mathbf{r})$ for `cavity`, `tube`, `dam`, `cylinder`).
2. **Inference-Time `PxD-SCF` Masked-Domain Variational Pressure Projection**:
   - Enforce exact discrete incompressibility $\nabla \cdot \mathbf{u} = 0$ on arbitrary masked 2D fluid domains $\Omega_f \subseteq [0, L_x] \times [0, L_y]$ (solid walls, moving lid, inlet/outlet faces, and immersed obstacles such as cylinders or steps) by solving the strictly convex variational problem:
     $$\min_{p} \mathcal{J}(p; \mathbf{u}^*) = \frac{1}{2}\int_{\Omega_f} \left\|\mathbf{u}^* - \alpha(\mathbf{r})\nabla p\right\|_2^2\,\mathrm{d}V$$
     via Preconditioned Conjugate Gradient (PCG) to machine precision ($< 10^{-11}$ in `float64`, $< 10^{-6}$ in `float32`).
   - Support both uniform $\alpha = 1$ and variable-coefficient $\alpha(\mathbf{r}) = 1/\rho(\mathbf{r}) > 0$.
   - Zero normal flux across solid/obstacle faces, exact prescribed normal flux on Dirichlet inlet/lid faces, and pressure-anchored (Dirichlet $p=0$) outflow faces when present (otherwise volume-mean-zero gauge).
3. **Zero-Unroll Sternheimer Implicit Adjoint (`torch.autograd.Function`)**:
   - Differentiate through the converged PCG fixed point via **one linear adjoint PCG solve** without unrolling PCG iterations, supporting gradients with respect to tentative velocity $\mathbf{u}^*$, boundary fluxes, and variable coefficient $\alpha(\mathbf{r})$ (and pressure output $p$).
   - Verify exact gradient agreement against central finite differences to $< 10^{-5}$ relative error in `float64`.
4. **End-to-End Differentiable Sparse-Sensor Inversion & Condition Optimization**:
   - Using sparse, noisy velocity/pressure probes inside the domain, backpropagate through multi-step `PxD-Fluid-World` rollouts + Sternheimer implicit adjoint to recover unknown operating conditions (e.g., unknown inlet/lid speed $U_{\mathrm{in}}$ and viscosity $\mu$ / Reynolds number $Re$).
5. **CFDBench Ready + Self-Contained Fast CPU Verification**:
   - Native loader for `chen-yingfa/CFDBench` directory layout (`{cavity,tube,dam,cylinder}/{bc,geo,prop}/caseXXXX/{u.npy,v.npy,case.json}`) plus a CLI/script (`scripts/download_cfdbench.py`) to fetch subsets from Hugging Face (`chen-yingfa/CFDBench`).
   - Built-in differentiable 2D incompressible NS fine-grid Oracle (`oracle_ns2d.py`, MAC staggered grid using the same `PxD-SCF` masked projection) supporting lid-driven cavity, channel/tube flow, and cylinder-obstacle flow so that **all unit tests, training smoke tests, and sensor-inversion benchmarks run deterministically on CPU in `< 30 s`** without requiring the 13.4 GB CFDBench download first.

---

### 2. Package Architecture (`src/pxd_fluid_world/`)

Create the following modular, well-typed package layout:

1. `pyproject.toml`:
   - Package name `pxd-fluid-world`, version `0.1.0`, `requires-python = ">=3.10"`, dependencies `torch`, `numpy`, optional `[dev]` (`pytest`, `ruff`) and `[data]` (`huggingface_hub`).
   - Console entry point `pxd-fluid-bench = "pxd_fluid_world.cli:main"`.
2. `src/pxd_fluid_world/__init__.py`:
   - Clean public exports.
3. `src/pxd_fluid_world/geometry.py`:
   - `DomainMask` / `MaskedMACGrid`: 2D MAC staggered grid `(nx, ny, lx, ly)` with binary fluid cell mask `fluid_mask` `(nx, ny)`, face masks (interior fluid-fluid faces, Dirichlet inflow/lid faces, pressure-outlet faces, solid impermeable faces), and builders for canonical CFDBench geometries:
     - `make_cavity_domain(nx, ny, lx=1.0, ly=1.0, u_lid=1.0)`
     - `make_tube_domain(nx, ny, lx=2.0, ly=1.0, u_in=1.0)`
     - `make_cylinder_domain(nx, ny, lx=2.0, ly=1.0, cx=0.5, cy=0.5, radius=0.15, u_in=1.0)`
     - `make_dam_domain(nx, ny, lx=2.0, ly=1.0, step_x=0.8, step_h=0.4, u_in=1.0)`
   - Collocated ↔ MAC staggered conversion helpers (`collocated_to_mac`, `mac_to_collocated`) so `CFDBench` `(T, 64, 64)` collocated arrays map cleanly onto MAC faces and back.
4. `src/pxd_fluid_world/elliptic_scf.py`:
   - `MaskedEllipticSCF`: General masked-domain finite-volume `PxD-SCF` variational pressure projection on `MaskedMACGrid`.
   - Exact discrete compatibility: `D = -V^{-1} G^T W` on active interior fluid faces so `-D alpha G` is strictly symmetric positive semi-definite (SPD when any outlet face has $p=0$, or SPD on the mean-zero fluid subspace when all boundaries are velocity-prescribed).
   - Batched Jacobi/Chebyshev-or-SSOR preconditioned CG (`_pcg`) with compensated refinement step for `float32`/fine grids.
   - Custom `torch.autograd.Function` `_SternheimerMaskedProjection` implementing exact zero-unroll implicit differentiation for `(u_proj, p)` w.r.t. `(u_star, bc_flux, alpha)`.
   - Must handle arbitrary leading batch dimensions `(*B, ...)`, `float32` and `float64`, CPU and CUDA.
5. `src/pxd_fluid_world/oracle_ns2d.py`:
   - `NS2DConfig`, `NS2DOracle`: Semi-implicit / explicit RK2 + `MaskedEllipticSCF` projection 2D incompressible Navier–Stokes solver on `MaskedMACGrid` for generating ground-truth multi-condition trajectories across `(u_in/u_lid, rho, mu, geometry)` for verification and synthetic benchmarks.
   - Enforces exact discrete divergence $\|\nabla\cdot\mathbf{u}\|_\infty < 10^{-11}$ (`float64`) at every step, tracks kinetic energy and enstrophy diagnostics.
6. `src/pxd_fluid_world/cfdbench.py`:
   - `CFDBenchCase`, `CFDBenchDataset` (`torch.utils.data.Dataset`):
     - Reads `chen-yingfa/CFDBench` directory structure `{problem}/{subset}/caseXXXX/{u.npy,v.npy,case.json}`.
     - Parses operating condition vector `(u_bc, rho, mu, re_approx, lx, ly, ...)` and reconstructs geometry mask cleanly from `case.json` + zero-velocity solid region detection when needed.
     - Returns `(u_seq, v_seq, cond_vec, domain_mask, meta)` ready for PyTorch `DataLoader`.
   - Also provides `SyntheticCFDBenchDataset` that generates an on-the-fly multi-condition dataset using `NS2DOracle` in the exact same tensor format so training & evaluation pipelines work immediately without downloading 13.4 GB.
7. `src/pxd_fluid_world/world_model.py`:
   - `ConditionEncoder`: Maps operating parameters `(rho, mu, log_re, u_bc, domain_stats)` to FiLM modulation embeddings.
   - `MaskedLatentAutoencoder`: Multi-scale conv/residual encoder-decoder with explicit geometry mask channels and boundary-value preservation, compressing `(2, H, W)` + mask onto coarse latent grid `(C, H//s, W//s)` (default `s=2`).
   - `PxDFluidWorldModel`:
     - Conditioned latent dynamics step (`dt`-aware residual / FiLM-conditioned neural operator in latent space) + decoded tentative velocity field + **inference-time `MaskedEllipticSCF` variational projection** enforcing exact $\nabla\cdot\mathbf{u}=0$ and exact boundary conditions (`u_bc`, solid mask) at every rollout step.
     - Exposes `step(u_mac, cond, grid, dt)` and `rollout(u0_mac, cond, grid, steps, dt)` with full differentiability through `Sternheimer` implicit adjoint!
     - Also provides a matched-parameter `UnconstrainedFluidBaseline` (without `PxD-SCF` projection) for quantitative conservation & rollout-stability comparison.
8. `src/pxd_fluid_world/inverse_sensors.py`:
   - `SparseSensorSpec`, `InversionResult`:
   - `invert_operating_conditions(...)`: Given sparse, noisy velocity probes at a few interior locations over a short rollout window, optimizes unknown `(u_bc, mu)` (or boundary profile parameters) via Adam / L-BFGS using exact end-to-end gradients through `PxDFluidWorldModel` (or `NS2DOracle`) + `MaskedEllipticSCF` Sternheimer adjoint.
9. `src/pxd_fluid_world/cli.py`:
   - `pxd-fluid-bench` CLI with subcommands / modes (`--mode fast-cpu`, `--dataset synthetic|cfdbench`, `--output json`) to run a reproducible end-to-end verification benchmark comparing `PxDFluidWorldModel` vs `UnconstrainedFluidBaseline` and running a sparse-sensor inversion test.
10. `scripts/download_cfdbench.py`:
    - Clean helper script using `huggingface_hub.snapshot_download` to pull selected problems/subsets (e.g., `--problem cylinder --subset bc prop`) from `chen-yingfa/CFDBench` into `data/cfdbench/`.
11. `README.md` & `.gitignore`:
    - Concise, technical README with architecture overview, equations, installation, CFDBench download instructions, Python API quickstart, and real measured CPU benchmark numbers from `benchmarks/fluid_world_benchmark.json`.

---

### 3. Verification Requirements

Use Python interpreter: `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`.

Write a thorough, fast, deterministic CPU test suite in `tests/`:
1. `tests/test_elliptic_scf.py`:
   - Exact discrete divergence $\|\nabla\cdot\mathbf{u}_{\mathrm{proj}}\|_\infty < 10^{-11}$ (`float64`) across all 4 geometries (`cavity`, `tube`, `cylinder`, `dam`) and both constant & variable $\alpha(\mathbf{r})$.
   - Exact zero normal flux into solid obstacles and exact prescribed normal flux on inlet/lid faces.
   - **Sternheimer implicit adjoint gradient check**: Compare `torch.autograd.grad` of a nonlinear scalar loss of `(u_proj, p)` w.r.t. `u_star`, `bc_flux`, and `alpha` against central finite differences (`rel_err < 1e-5` in `float64`) on both closed (`cavity`) and open-obstacle (`cylinder`) domains!
2. `tests/test_oracle_and_cfdbench.py`:
   - `NS2DOracle` stability, divergence-free rollout across multiple `(u_bc, mu)` conditions on cavity and cylinder domains.
   - `CFDBenchDataset` loader test using a temporary mock CFDBench directory (`cavity/bc/case0000/{u.npy,v.npy,case.json}` + `cylinder/prop/case0001/...`) verifying exact shapes, condition parsing, and mask extraction.
3. `tests/test_world_model_and_inversion.py`:
   - `PxDFluidWorldModel` multi-condition forward rollout preserves exact $\nabla\cdot\mathbf{u}=0$ ($< 10^{-11}$ in `float64`, $< 10^{-5}$ in `float32`), strictly outperforming `UnconstrainedFluidBaseline` on mass conservation.
   - End-to-end gradient flow check from multi-step rollout sensor loss back to operating conditions `(u_bc, mu)` through Sternheimer adjoint.
   - Sparse-sensor inversion smoke test recovering synthetic `(u_bc, mu)` from noisy probes with $< 5\%$ relative error on CPU.

Run and verify:
- `pytest -q` (100% pass, 0 skipped, 0 failures)
- `ruff check src tests scripts benchmarks` (0 errors, if `ruff` is installed)
- Run the benchmark CLI (`python -m pxd_fluid_world.cli --mode fast-cpu --output benchmarks/fluid_world_benchmark.json`) and record the real measured metrics in `README.md`.
- Do NOT touch any file inside `G:\antigravity\MD World Model`.
- Initialize git in `G:\antigravity\PxD-Fluid-World` and make a clean initial commit (do not fail if remote push isn't authenticated yet).
