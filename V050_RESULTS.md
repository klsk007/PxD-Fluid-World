# PxD-Fluid-World 0.5.0

[![arXiv](https://img.shields.io/badge/arXiv-2612.24987-b31b1b.svg)](https://arxiv.org/abs/2612.24987)

> **Paper**: Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).

### Animated Demonstrations

#### 1. Hard-Projected `MaskedEllipticSCF` Incompressibility vs. Unprojected Porous Wake Rollout
![MaskedEllipticSCF hard incompressibility vs unprojected wake rollout](docs/assets/fluid_wake_scf_vs_noscf.gif)
*Non-convex L-shaped obstacle with $100{:}1$ Brinkman permeability contrast and 24 sparse velocity probes: `MaskedEllipticSCF` maintains machine-precision divergence ($\max|\nabla\cdot\mathbf{u}| \sim 10^{-14}$) and clean wake vortex shedding ($58.4\times$ fewer $256^2$ PCG iterations via cached V-cycle multigrid), whereas omitting the elliptic SCF loop corrupts the wake.*

#### 2. 24-Probe Blind Obstacle Tomography via Zero-Unroll Sternheimer Adjoints
![24-probe coarse-to-fine elliptic pressure tomography vs 4-step porous dynamics](docs/assets/fluid_4dvar_tomography.gif)
*Coarse-to-fine ($16^2 \to 32^2 \to 64^2$) 4D-Var free-form obstacle inversion from 24 noisy downstream probes ($97.9\times$ faster gradients than $4{,}096\text{-D}$ finite differences): instantaneous $t=0$ elliptic pressure projection achieves $\mathrm{IoU} = 0.908$ in $1.7~\mathrm{s}$, outperforming 4-step porous dynamics ($\mathrm{IoU} = 0.365$).*

---

Which gains in obstacle reconstruction come from the pressure solver, grid resolution and learned dynamics? We tested all three on one NVIDIA L40 using sharp-wall synthetic measurements and differentiable porous inverse models.

- **Pressure solve.** Adaptive multigrid met the <45-iteration target on both 256² bodies. Reusing plans saved 83.3% of variable-coefficient setups and yielded a 1.038× overall speedup at 256².
- **Learned inversion.** Jacobian matching met the mean viscosity tangent targets (cosine 0.882, norm ratio 0.909). Mean IoU **0.498**, viscosity error **52.3%** and fit time **13.50 s** missed the respective targets of 0.71, <12% and 3–5 s. The 64² PDE was faster and more accurate on all three measures.
- **Far wake.** MUSCL improved shape overlap and the fit to downstream measurements. Its 76.2% viscosity error exceeded upwind’s 15.8%. A better fit to sparse measurements did not establish viscosity identifiability.

[GPU results and figure data](benchmarks/v050_gpu_benchmark.json) · [CPU probe audit](benchmarks/v050_probe_audit.json) · [Upgrade spec](V050_UPGRADE_SPEC.md) · [v0.4.0](V040_RESULTS.md) · [v0.3.0](V030_RESULTS.md) · [v0.2.0](V020_RESULTS.md)

## 1 · Pressure projection on masked grids

**The 256² iteration cliff is gone in these tests.** With a cold start, multigrid took 24–32 primary iterations at 256². On the variable-coefficient L, the mean fell from 1,870 with Jacobi to 32 with multigrid. Reusing the previous impulse brought that to 29.17 and XL gave the same mean. The choice of preconditioner had the largest effect.

[The paired benchmark](benchmarks/solver_v050.py) supplies the same six smoothly varying provisional MAC fields to each method on a masked L and a staggered pair. The unit coefficient is spatially uniform. The 100∶1 case adds a circular patch of α = 0.01 in the fluid. The table reports mean primary PCG iterations including the first cold frame. **J** denotes Jacobi, **MG** a symmetric V-cycle with two pre- and post-smoothing sweeps, **prev** the last converged impulse (Warm-1), and **XL** the extended-Lagrangian predictor. All starts use the same pressure tolerance. Warm starts affect only the primary solve.

| Grid | Body | α | J cold | J prev | J XL | MG cold | MG prev | MG XL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64² | L | 1 | 460.00 | 432.00 | 428.83 | 19.00 | 17.33 | 17.00 |
| 64² | L | 100∶1 | 463.00 | 432.17 | 429.50 | 24.00 | 21.50 | 21.17 |
| 64² | Pair | 1 | 454.00 | 425.83 | 423.33 | 19.67 | 17.50 | 17.17 |
| 64² | Pair | 100∶1 | 456.00 | 428.83 | 425.17 | 23.50 | 21.33 | 21.00 |
| 128² | L | 1 | 929.17 | 869.83 | 862.83 | 22.00 | 20.33 | 20.00 |
| 128² | L | 100∶1 | 934.00 | 872.67 | 864.17 | 28.00 | 25.33 | 25.00 |
| 128² | Pair | 1 | 912.50 | 854.00 | 849.50 | 22.00 | 19.50 | 19.17 |
| 128² | Pair | 100∶1 | 909.67 | 857.67 | 853.00 | 28.00 | 25.33 | 25.00 |
| 256² | L | 1 | 1862.00 | 1744.33 | 1727.83 | 26.00 | 23.50 | 23.17 |
| 256² | L | 100∶1 | 1870.00 | 1750.83 | 1733.50 | 32.00 | 29.17 | 29.17 |
| 256² | Pair | 1 | 1824.17 | 1710.67 | 1700.17 | 24.00 | 21.50 | 21.17 |
| 256² | Pair | 100∶1 | 1821.33 | 1712.33 | 1708.17 | 32.00 | 28.67 | 28.50 |

The [solver](src/pxd_fluid_world/elliptic_scf.py) coarsens these grids to 16² before the dense bottom solve. At 256² the levels are 256, 128, 64, 32 and 16 cells per side. Each batched PCG entry freezes on convergence. A device-side mask protects inactive denominators, and a count at each eight-iteration boundary recovers the actual iteration count. This removes seven of eight **within-block** host checks. Partial final blocks, initial and final checks and other synchronizations remain. Fewer active iterations need not save a block of work.

The worst float64 divergence was **2.27 × 10⁻¹³** across all 108 sequences. The largest absolute velocity or gradient difference from cached cold Jacobi was 4.18 × 10⁻¹⁴. A separate CUDA graph check changed the coefficient between trials and found zero difference from eager PCG on its two 64² test cases. Replay copies the current coefficients and recurrence state into scratch buffers.

### What caching saved

For variable α, `solver.prepare(alpha)` cut MG builds from six to one per sequence (83.3%). The table shows **milliseconds per frame** averaged over both shapes and all three starts. Ratios divide the rebuild mean by the reuse mean. Setup includes face weights, diagonals, hierarchy construction and the coarse inverse. Total includes primary and refinement solves, differentiation of mean square velocity, the adjoint and measurement overhead.

| Grid | Build setup | Reuse setup | Build total | Reuse total | Setup ratio | Total ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64² | 2.406 | 0.388 | 25.109 | 23.069 | 6.20× | 1.088× |
| 128² | 2.698 | 0.436 | 41.195 | 38.975 | 6.19× | 1.057× |
| 256² | 3.080 | 0.515 | 72.378 | 69.718 | 5.98× | 1.038× |

The setup saving translates to a smaller wall-clock gain because PCG dominates. The unit-coefficient hierarchy already persists for a given grid and smoothing count. Peak memory is incremental live CUDA tensor storage above warmed inputs, including retained outputs. These measurements do not establish an eightfold reduction in whole-program memory.

![PCG iteration counts, per-frame solver times and setup savings](outputs/v050_solver_ablation_256.png)

**Figure 1.** (a) Mean primary iterations use one logarithmic color scale, low in pale green and high in navy. (b) Stacked time per variable-α 256² frame averages both masks. The horizontal scales differ. Gold indicates setup, blue primary, light blue refinement, teal adjoint and gray remaining work. (c) Per-frame MG timings and ratios average all starts and both bodies.

<details>
<summary>All 108 timed sequences, with component totals and peak memory</summary>

Each row covers six forward and six backward projections. Times are synchronized sequence totals in ms, with graph capture and warm-up excluded. Build prepares a plan on each call. Reuse prepares once. Uniform MG uses its grid cache in both. The JSON also records all per-frame iteration counts.

| Grid | Body | α | PC | Start | Plan | Setup | Primary | Refine | Adjoint | Total | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64² | L | 1 | J | Cold | Reuse | 0.35 | 170.63 | 11.40 | 154.82 | 348.44 | 1.37 |
| 64² | L | 1 | J | Warm-1 | Reuse | 0.37 | 161.23 | 11.37 | 154.95 | 339.26 | 1.40 |
| 64² | L | 1 | J | XL | Reuse | 0.36 | 159.96 | 11.28 | 154.29 | 336.69 | 1.43 |
| 64² | L | 1 | MG | Cold | Reuse | 0.35 | 52.58 | 22.69 | 51.85 | 135.33 | 1.37 |
| 64² | L | 1 | MG | Cold | Build | 2.22 | 52.76 | 22.87 | 51.91 | 138.57 | 1.50 |
| 64² | L | 1 | MG | Warm-1 | Reuse | 0.36 | 52.82 | 22.36 | 51.55 | 135.49 | 1.40 |
| 64² | L | 1 | MG | Warm-1 | Build | 2.07 | 52.59 | 22.27 | 51.26 | 136.41 | 1.50 |
| 64² | L | 1 | MG | XL | Reuse | 0.33 | 52.09 | 22.28 | 51.26 | 134.36 | 1.43 |
| 64² | L | 1 | MG | XL | Build | 2.08 | 50.17 | 22.30 | 51.32 | 134.41 | 1.56 |
| 64² | L | 100∶1 | J | Cold | Reuse | 0.38 | 169.90 | 11.33 | 157.02 | 349.14 | 1.52 |
| 64² | L | 100∶1 | J | Warm-1 | Reuse | 0.42 | 161.15 | 11.24 | 156.92 | 339.49 | 1.55 |
| 64² | L | 100∶1 | J | XL | Reuse | 0.37 | 160.05 | 11.44 | 157.46 | 340.14 | 1.58 |
| 64² | L | 100∶1 | MG | Cold | Reuse | 2.38 | 52.99 | 22.68 | 51.98 | 138.76 | 2.32 |
| 64² | L | 100∶1 | MG | Cold | Build | 13.94 | 52.72 | 22.73 | 51.99 | 150.33 | 4.10 |
| 64² | L | 100∶1 | MG | Warm-1 | Reuse | 2.24 | 53.01 | 22.64 | 51.60 | 137.57 | 2.32 |
| 64² | L | 100∶1 | MG | Warm-1 | Build | 17.52 | 53.38 | 22.76 | 52.03 | 154.61 | 4.10 |
| 64² | L | 100∶1 | MG | XL | Reuse | 2.40 | 53.30 | 22.80 | 51.80 | 138.64 | 2.32 |
| 64² | L | 100∶1 | MG | XL | Build | 13.71 | 52.88 | 22.61 | 52.09 | 150.38 | 4.16 |
| 64² | Pair | 1 | J | Cold | Reuse | 0.35 | 166.97 | 9.89 | 151.64 | 338.81 | 1.37 |
| 64² | Pair | 1 | J | Warm-1 | Reuse | 0.39 | 157.68 | 10.38 | 150.91 | 329.65 | 1.40 |
| 64² | Pair | 1 | J | XL | Reuse | 0.37 | 156.01 | 9.66 | 150.74 | 326.43 | 1.43 |
| 64² | Pair | 1 | MG | Cold | Reuse | 0.34 | 52.19 | 22.34 | 51.38 | 134.13 | 1.37 |
| 64² | Pair | 1 | MG | Cold | Build | 2.20 | 53.03 | 22.96 | 52.13 | 139.37 | 1.50 |
| 64² | Pair | 1 | MG | Warm-1 | Reuse | 0.36 | 53.79 | 23.17 | 52.20 | 138.40 | 1.40 |
| 64² | Pair | 1 | MG | Warm-1 | Build | 2.10 | 52.94 | 22.76 | 51.58 | 137.79 | 1.50 |
| 64² | Pair | 1 | MG | XL | Reuse | 0.33 | 50.31 | 22.32 | 51.63 | 133.06 | 1.43 |
| 64² | Pair | 1 | MG | XL | Build | 2.09 | 50.50 | 22.51 | 51.43 | 135.07 | 1.56 |
| 64² | Pair | 100∶1 | J | Cold | Reuse | 0.36 | 167.58 | 11.20 | 154.61 | 344.91 | 1.52 |
| 64² | Pair | 100∶1 | J | Warm-1 | Reuse | 0.36 | 158.21 | 9.31 | 154.70 | 333.44 | 1.55 |
| 64² | Pair | 100∶1 | J | XL | Reuse | 0.50 | 157.20 | 9.80 | 154.65 | 332.97 | 1.58 |
| 64² | Pair | 100∶1 | MG | Cold | Reuse | 2.43 | 52.66 | 22.51 | 51.88 | 137.68 | 2.32 |
| 64² | Pair | 100∶1 | MG | Cold | Build | 13.72 | 52.33 | 22.59 | 51.75 | 148.55 | 4.10 |
| 64² | Pair | 100∶1 | MG | Warm-1 | Reuse | 2.29 | 53.93 | 23.07 | 52.28 | 140.48 | 2.32 |
| 64² | Pair | 100∶1 | MG | Warm-1 | Build | 14.08 | 53.32 | 22.82 | 52.03 | 151.20 | 4.10 |
| 64² | Pair | 100∶1 | MG | XL | Reuse | 2.23 | 52.87 | 22.48 | 51.46 | 137.34 | 2.32 |
| 64² | Pair | 100∶1 | MG | XL | Build | 13.64 | 52.69 | 22.42 | 51.51 | 148.86 | 4.16 |
| 128² | L | 1 | J | Cold | Reuse | 0.41 | 410.16 | 27.26 | 363.72 | 814.17 | 5.42 |
| 128² | L | 1 | J | Warm-1 | Reuse | 0.39 | 385.82 | 27.54 | 363.58 | 791.98 | 5.54 |
| 128² | L | 1 | J | XL | Reuse | 0.39 | 381.49 | 29.36 | 363.83 | 790.60 | 5.67 |
| 128² | L | 1 | MG | Cold | Reuse | 0.39 | 83.44 | 34.64 | 82.55 | 210.04 | 5.42 |
| 128² | L | 1 | MG | Cold | Build | 2.11 | 82.53 | 34.36 | 81.79 | 209.63 | 5.95 |
| 128² | L | 1 | MG | Warm-1 | Reuse | 0.35 | 83.20 | 34.07 | 81.88 | 208.16 | 5.54 |
| 128² | L | 1 | MG | Warm-1 | Build | 2.14 | 83.11 | 34.37 | 81.84 | 210.43 | 5.95 |
| 128² | L | 1 | MG | XL | Reuse | 0.35 | 84.29 | 35.04 | 82.82 | 212.53 | 5.67 |
| 128² | L | 1 | MG | XL | Build | 2.28 | 84.21 | 34.69 | 82.33 | 212.88 | 6.20 |
| 128² | L | 100∶1 | J | Cold | Reuse | 0.38 | 410.47 | 26.88 | 370.81 | 822.50 | 6.04 |
| 128² | L | 100∶1 | J | Warm-1 | Reuse | 0.41 | 384.46 | 30.46 | 370.78 | 799.69 | 6.16 |
| 128² | L | 100∶1 | J | XL | Reuse | 0.42 | 380.18 | 29.49 | 369.73 | 792.54 | 6.29 |
| 128² | L | 100∶1 | MG | Cold | Reuse | 2.62 | 107.71 | 35.00 | 82.74 | 237.26 | 7.37 |
| 128² | L | 100∶1 | MG | Cold | Build | 16.50 | 107.88 | 35.28 | 83.14 | 252.30 | 9.23 |
| 128² | L | 100∶1 | MG | Warm-1 | Reuse | 2.57 | 104.02 | 34.80 | 82.43 | 232.65 | 7.49 |
| 128² | L | 100∶1 | MG | Warm-1 | Build | 16.65 | 104.03 | 34.66 | 82.76 | 247.96 | 9.23 |
| 128² | L | 100∶1 | MG | XL | Reuse | 2.69 | 100.65 | 34.78 | 82.94 | 231.43 | 7.62 |
| 128² | L | 100∶1 | MG | XL | Build | 15.99 | 99.66 | 34.68 | 82.69 | 243.03 | 9.48 |
| 128² | Pair | 1 | J | Cold | Reuse | 0.43 | 401.03 | 22.65 | 360.31 | 797.33 | 5.42 |
| 128² | Pair | 1 | J | Warm-1 | Reuse | 0.41 | 375.63 | 23.91 | 359.63 | 772.41 | 5.54 |
| 128² | Pair | 1 | J | XL | Reuse | 0.42 | 374.30 | 23.16 | 360.74 | 771.41 | 5.67 |
| 128² | Pair | 1 | MG | Cold | Reuse | 0.35 | 83.20 | 34.32 | 82.54 | 209.79 | 5.42 |
| 128² | Pair | 1 | MG | Cold | Build | 2.21 | 83.01 | 34.82 | 82.87 | 212.45 | 5.95 |
| 128² | Pair | 1 | MG | Warm-1 | Reuse | 0.34 | 83.80 | 34.42 | 82.80 | 211.29 | 5.54 |
| 128² | Pair | 1 | MG | Warm-1 | Build | 2.21 | 83.55 | 34.41 | 82.51 | 212.33 | 5.95 |
| 128² | Pair | 1 | MG | XL | Reuse | 0.40 | 83.82 | 34.58 | 82.43 | 211.57 | 5.67 |
| 128² | Pair | 1 | MG | XL | Build | 2.28 | 83.73 | 34.48 | 82.42 | 212.88 | 6.20 |
| 128² | Pair | 100∶1 | J | Cold | Reuse | 0.48 | 399.29 | 20.23 | 362.71 | 794.99 | 6.04 |
| 128² | Pair | 100∶1 | J | Warm-1 | Reuse | 0.42 | 377.48 | 23.28 | 364.00 | 777.66 | 6.16 |
| 128² | Pair | 100∶1 | J | XL | Reuse | 0.41 | 376.25 | 23.36 | 364.87 | 780.77 | 6.29 |
| 128² | Pair | 100∶1 | MG | Cold | Reuse | 2.59 | 107.59 | 34.71 | 82.77 | 236.79 | 7.37 |
| 128² | Pair | 100∶1 | MG | Cold | Build | 16.15 | 107.31 | 34.96 | 83.02 | 251.52 | 9.23 |
| 128² | Pair | 100∶1 | MG | Warm-1 | Reuse | 2.58 | 104.96 | 34.77 | 82.54 | 234.17 | 7.49 |
| 128² | Pair | 100∶1 | MG | Warm-1 | Build | 16.24 | 103.93 | 34.61 | 82.86 | 247.44 | 9.23 |
| 128² | Pair | 100∶1 | MG | XL | Reuse | 2.65 | 100.38 | 35.19 | 83.22 | 230.79 | 7.62 |
| 128² | Pair | 100∶1 | MG | XL | Build | 15.59 | 99.20 | 34.29 | 82.34 | 240.78 | 9.48 |
| 256² | L | 1 | J | Cold | Reuse | 0.48 | 1400.26 | 119.14 | 1230.08 | 2767.69 | 21.58 |
| 256² | L | 1 | J | Warm-1 | Reuse | 0.43 | 1314.06 | 113.00 | 1231.71 | 2677.71 | 22.08 |
| 256² | L | 1 | J | XL | Reuse | 0.46 | 1300.28 | 118.27 | 1230.56 | 2671.48 | 22.58 |
| 256² | L | 1 | MG | Cold | Reuse | 0.38 | 174.92 | 53.54 | 134.43 | 374.24 | 21.58 |
| 256² | L | 1 | MG | Cold | Build | 2.41 | 175.13 | 54.33 | 134.50 | 376.88 | 23.70 |
| 256² | L | 1 | MG | Warm-1 | Reuse | 0.38 | 141.47 | 53.17 | 133.37 | 338.18 | 22.08 |
| 256² | L | 1 | MG | Warm-1 | Build | 2.40 | 141.64 | 53.31 | 133.97 | 341.82 | 23.70 |
| 256² | L | 1 | MG | XL | Reuse | 0.40 | 142.89 | 54.04 | 134.31 | 341.94 | 22.58 |
| 256² | L | 1 | MG | XL | Build | 2.31 | 142.10 | 54.85 | 133.78 | 343.55 | 24.70 |
| 256² | L | 100∶1 | J | Cold | Reuse | 0.65 | 1404.49 | 104.44 | 1252.91 | 2778.26 | 24.08 |
| 256² | L | 100∶1 | J | Warm-1 | Reuse | 0.41 | 1317.27 | 110.19 | 1255.02 | 2699.30 | 24.58 |
| 256² | L | 100∶1 | J | XL | Reuse | 0.43 | 1305.40 | 113.01 | 1252.72 | 2689.08 | 25.08 |
| 256² | L | 100∶1 | MG | Cold | Reuse | 3.16 | 175.89 | 54.54 | 174.96 | 418.63 | 27.92 |
| 256² | L | 100∶1 | MG | Cold | Build | 18.51 | 175.55 | 55.70 | 174.80 | 436.12 | 33.89 |
| 256² | L | 100∶1 | MG | Warm-1 | Reuse | 3.21 | 176.71 | 54.18 | 175.44 | 421.15 | 28.42 |
| 256² | L | 100∶1 | MG | Warm-1 | Build | 19.33 | 176.23 | 54.12 | 174.91 | 436.79 | 33.89 |
| 256² | L | 100∶1 | MG | XL | Reuse | 2.94 | 175.99 | 54.24 | 175.27 | 419.88 | 28.92 |
| 256² | L | 100∶1 | MG | XL | Build | 18.44 | 176.05 | 54.26 | 174.76 | 434.91 | 34.89 |
| 256² | Pair | 1 | J | Cold | Reuse | 0.44 | 1373.27 | 82.69 | 1214.46 | 2688.45 | 21.58 |
| 256² | Pair | 1 | J | Warm-1 | Reuse | 0.41 | 1287.42 | 93.40 | 1213.40 | 2611.62 | 22.08 |
| 256² | Pair | 1 | J | XL | Reuse | 0.47 | 1277.89 | 91.41 | 1212.10 | 2597.68 | 22.58 |
| 256² | Pair | 1 | MG | Cold | Reuse | 0.38 | 135.26 | 54.16 | 134.53 | 335.09 | 21.58 |
| 256² | Pair | 1 | MG | Cold | Build | 2.28 | 134.86 | 53.82 | 133.67 | 334.37 | 23.70 |
| 256² | Pair | 1 | MG | Warm-1 | Reuse | 0.38 | 135.87 | 53.95 | 134.32 | 334.56 | 22.08 |
| 256² | Pair | 1 | MG | Warm-1 | Build | 2.24 | 134.67 | 53.16 | 133.53 | 333.41 | 23.70 |
| 256² | Pair | 1 | MG | XL | Reuse | 0.38 | 134.88 | 53.46 | 134.14 | 333.04 | 22.58 |
| 256² | Pair | 1 | MG | XL | Build | 2.50 | 136.37 | 54.61 | 135.19 | 339.37 | 24.70 |
| 256² | Pair | 100∶1 | J | Cold | Reuse | 0.50 | 1368.08 | 81.30 | 1230.12 | 2696.23 | 24.08 |
| 256² | Pair | 100∶1 | J | Warm-1 | Reuse | 0.41 | 1289.44 | 88.84 | 1229.60 | 2624.94 | 24.58 |
| 256² | Pair | 100∶1 | J | XL | Reuse | 0.42 | 1284.76 | 87.02 | 1231.15 | 2620.46 | 25.08 |
| 256² | Pair | 100∶1 | MG | Cold | Reuse | 3.02 | 174.87 | 53.51 | 174.30 | 416.03 | 27.92 |
| 256² | Pair | 100∶1 | MG | Cold | Build | 18.24 | 175.62 | 54.02 | 174.80 | 434.18 | 33.89 |
| 256² | Pair | 100∶1 | MG | Warm-1 | Reuse | 3.14 | 176.47 | 53.98 | 175.14 | 419.44 | 28.42 |
| 256² | Pair | 100∶1 | MG | Warm-1 | Build | 18.61 | 175.54 | 53.90 | 174.95 | 433.69 | 33.89 |
| 256² | Pair | 100∶1 | MG | XL | Reuse | 3.07 | 175.07 | 53.46 | 173.89 | 414.70 | 28.92 |
| 256² | Pair | 100∶1 | MG | XL | Build | 17.75 | 174.71 | 53.33 | 173.88 | 429.93 | 34.89 |

</details>

## 2 · Equal-resolution 4D-Var controls

**Coarsening accounts for the timing advantage over the 128² PDE.** At 64² the projected JM network took 15% longer than the PDE. It improved the viscosity tangent norm ratio from 0.574 to 0.909, yet returned a larger viscosity error on three of four shapes. The MSE-only network had better IoU than JM on every shape. All five optimized methods had worse mean viscosity error than the fixed starting guess of 15.42%.

No SCF achieved the best mean overlap and shortest optimized fit. Its peak divergence was about 121 and its strict wake velocity RMSE was the largest among the fitted models. The fine PDE had the smallest mean wake errors. The maps show false positives near the inlet for the bar and L, and several projected fits miss much of the downstream member of the pair.

### Four-case means

| Method | IoU | Dice | Chamfer | Vel. | Curl | U % | μ % | Cos. | Ratio | Div. | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-Init | 0.0000 | 0.0000 | — | 0.06751 | 0.9674 | 4.76 | 15.42 | 0.8063 | 0.5020 | 2.94e-14 | 0.10 |
| Fine PDE | 0.5352 | 0.6900 | 2.0897 | 0.00668 | 0.4328 | 0.34 | 27.05 | 0.8842 | 0.8988 | 8.53e-14 | 33.96 |
| Coarse PDE | 0.5245 | 0.6805 | 2.1221 | 0.00935 | 0.8245 | 0.29 | 20.23 | 0.8699 | 0.5736 | 4.26e-14 | 11.73 |
| PxD JM | 0.4984 | 0.6504 | 2.1444 | 0.01199 | 0.7530 | 0.53 | 52.28 | 0.8817 | 0.9088 | 4.26e-14 | 13.50 |
| PxD MSE | 0.5210 | 0.6723 | 2.0347 | 0.00827 | 0.4417 | 0.18 | 27.78 | 0.8094 | 0.6046 | 4.26e-14 | 13.49 |
| No SCF | 0.6806 | 0.8067 | 1.7026 | 0.03194 | 1.1956 | 2.17 | 21.48 | 0.8565 | 0.7174 | 1.21e+02 | 5.27 |

Each body contributes equally. **Vel.** and **Curl** are strict wake RMSE, **U %** and **μ %** are absolute relative errors, **Div.** is the maximum absolute native MAC divergence over all cases, and **s** is mean synchronized time per case. **Cos.** and **Ratio** compare viscosity tangents as defined below. Chamfer is measured in coarse cells. A blank mask has undefined boundary distance, shown as a dash.

![Sharp and reconstructed obstacles, vorticity and metrics for every inverse engine](outputs/v050_equal_res_4dvar_matrix.png)

**Figure 2.** (a) Each row gives a different held-out shape, final vorticity and fitted intersection over union (IoU). The grid labels describe the native mask. Vorticity is on the common 64² grid. (b) The green row marks Jacobian matching (JM). Metrics are four-case means except for peak divergence. Costs include a separate amortized estimate.

<details>
<summary>All 24 holdout evaluations</summary>

| Body | Method | IoU | Dice | Chamfer | Vel. | Curl | U % | μ % | Cos. | Ratio | Div. | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| disk | Fixed-Init | 0.0000 | 0.0000 | — | 0.03199 | 0.7204 | 4.17 | 6.67 | 0.8581 | 0.5803 | 2.94e-14 | 0.11 |
| disk | Fine PDE | 0.6429 | 0.7826 | 1.1464 | 0.00430 | 0.4226 | 0.06 | 27.37 | 0.9358 | 0.9221 | 5.68e-14 | 32.50 |
| disk | Coarse PDE | 0.6122 | 0.7595 | 1.2383 | 0.00904 | 0.9284 | 0.04 | 13.62 | 0.9263 | 0.5812 | 3.91e-14 | 11.49 |
| disk | PxD JM | 0.6531 | 0.7901 | 1.1083 | 0.01192 | 1.0888 | 0.32 | 79.23 | 0.9332 | 0.9468 | 4.26e-14 | 13.53 |
| disk | PxD MSE | 0.6633 | 0.7975 | 1.0702 | 0.00399 | 0.3422 | 0.16 | 37.46 | 0.8840 | 0.6103 | 4.00e-14 | 13.43 |
| disk | No SCF | 0.7818 | 0.8776 | 0.6379 | 0.00799 | 0.6480 | 0.44 | 5.90 | 0.9114 | 0.7202 | 7.01e+01 | 5.30 |
| bar | Fixed-Init | 0.0000 | 0.0000 | — | 0.06117 | 1.3903 | 6.54 | 15.79 | 0.8007 | 0.4033 | 2.94e-14 | 0.10 |
| bar | Fine PDE | 0.5611 | 0.7189 | 3.0693 | 0.00546 | 0.1543 | 0.68 | 6.93 | 0.8879 | 0.8876 | 6.04e-14 | 35.10 |
| bar | Coarse PDE | 0.5389 | 0.7004 | 3.1358 | 0.01257 | 1.1610 | 0.74 | 6.59 | 0.8653 | 0.5921 | 4.26e-14 | 11.96 |
| bar | PxD JM | 0.5424 | 0.7033 | 3.0014 | 0.00620 | 0.1895 | 0.65 | 1.73 | 0.8808 | 0.9302 | 4.26e-14 | 13.45 |
| bar | PxD MSE | 0.5828 | 0.7364 | 2.6724 | 0.00525 | 0.3749 | 0.18 | 18.64 | 0.7787 | 0.6230 | 4.26e-14 | 13.48 |
| bar | No SCF | 0.5591 | 0.7172 | 3.9507 | 0.06661 | 2.1514 | 3.08 | 32.54 | 0.8478 | 0.7571 | 1.21e+02 | 5.29 |
| L | Fixed-Init | 0.0000 | 0.0000 | — | 0.09057 | 0.6243 | 1.96 | 33.33 | 0.7616 | 0.5159 | 2.94e-14 | 0.10 |
| L | Fine PDE | 0.5856 | 0.7386 | 2.2482 | 0.00987 | 0.5486 | 0.49 | 42.04 | 0.8318 | 0.8778 | 8.53e-14 | 35.88 |
| L | Coarse PDE | 0.6092 | 0.7571 | 2.2020 | 0.00823 | 0.4533 | 0.37 | 40.13 | 0.8190 | 0.5326 | 3.82e-14 | 12.03 |
| L | PxD JM | 0.5483 | 0.7082 | 2.2022 | 0.02154 | 1.0305 | 0.83 | 84.85 | 0.8306 | 0.8242 | 4.26e-14 | 13.52 |
| L | PxD MSE | 0.5543 | 0.7133 | 2.2645 | 0.01911 | 0.5408 | 0.28 | 28.36 | 0.7502 | 0.5765 | 3.20e-14 | 13.53 |
| L | No SCF | 0.6407 | 0.7810 | 1.5180 | 0.03577 | 0.5391 | 4.22 | 19.76 | 0.8013 | 0.6813 | 1.21e+02 | 5.35 |
| twins | Fixed-Init | 0.0000 | 0.0000 | — | 0.08632 | 1.1346 | 6.38 | 5.88 | 0.8046 | 0.5086 | 2.94e-14 | 0.10 |
| twins | Fine PDE | 0.3514 | 0.5200 | 1.8951 | 0.00709 | 0.6055 | 0.12 | 31.85 | 0.8811 | 0.9078 | 5.68e-14 | 32.37 |
| twins | Coarse PDE | 0.3378 | 0.5051 | 1.9123 | 0.00754 | 0.7551 | 0.01 | 20.56 | 0.8688 | 0.5883 | 3.55e-14 | 11.45 |
| twins | PxD JM | 0.2500 | 0.4000 | 2.2658 | 0.00832 | 0.7034 | 0.33 | 43.31 | 0.8822 | 0.9340 | 3.91e-14 | 13.51 |
| twins | PxD MSE | 0.2838 | 0.4421 | 2.1316 | 0.00472 | 0.5091 | 0.08 | 26.65 | 0.8248 | 0.6085 | 3.64e-14 | 13.52 |
| twins | No SCF | 0.7410 | 0.8512 | 0.7039 | 0.01738 | 1.4437 | 0.94 | 27.73 | 0.8656 | 0.7111 | 7.86e+01 | 5.12 |

</details>

### Matched inputs and optimization

- **Measurements.** A sharp 128² MAC oracle projects both stages of a midpoint RK2 scheme with conservative MUSCL transport. Each case uses four snapshots separated by 0.17/64, two sharp steps per snapshot. All methods receive identical noisy velocity series at 24 physical sites (σ = 0.002), verified by the stored observation hashes. Staggered velocities are interpolated before restriction. Near-body measurements include a disk probe whose interpolation stencil touches zero-velocity wall faces.
- **Holdouts.** Disk (U = 0.96, μ = 0.0015), tilted bar (1.07, 0.0019), L (1.02, 0.0012) and staggered pair (0.94, 0.0017). The 36 training masks are distinct from all four. These are new geometries in familiar shape families. Neither field labels nor true parameters enter the fits.
- **Control.** Fixed-Init evaluates the blank 64² PDE once, with U = 1, μ = 0.0016 and all logits at 4. Every optimized method starts there and fits 4,096 logits plus both conditions. Each 128² PDE logit covers a 2 × 2 block. The fine PDE takes two half-steps per observation and all 64² engines take one step. Comparing the coarse PDE with PxD isolates the learned correction at equal resolution. Fine versus coarse changes spatial and temporal resolution together.
- **Budget.** Each fit uses 48 geometry updates from probe MSE plus mean TV, solid fraction and late binarity penalties weighted by 0.06, 0.006 and up to 0.1. Adam starts at 1 with cosine decay. A narrowing Gaussian smooths the gradient, then the update directions progress through 16², 32² and 64² grids. A separate damped Gauss–Newton solve updates (log U, log μ) every six iterations using two batched forward differences of size 0.002. The log scales are 0.12 and 0.35, with damping 0.7 and box bounds [0.5, 1.4] and [0.0004, 0.003]. A final forward pass scores the last iterate.
- **Scoring.** Measurements use a unit square, unit density, uniform inflow, no-slip sides and a pressure outlet. A cell is solid at ≥50% occupancy. On the common 64² grid Dice is twice intersection over total area. Chamfer averages both directed mean Euclidean distances between four-neighbor boundaries in coarse cells. Face-flux restriction precedes cell averaging and differentiation. Strict wake errors cover all frames and y at x ≥ 0.625, downstream of all true bodies. Velocity combines both components. Vorticity is ∂v/∂x − ∂u/∂y. Peak divergence covers post-substep states including condition trials, excluding intermediate RK stages and initialization except in the projection-only control.

### What the networks learn

[Training](benchmarks/training_v050.py) uses the same initial weights, geometry batches, architecture and update schedule across the three networks. Each has 28,884 parameters, 16 channels and three Fourier modes. The learned correction adds advective and viscosity-scaled rates at both explicit stages. No SCF shares the weighted projected initialization and the JM loss but omits the pressure projections during evolution. MSE-only uses the projected V5 architecture with no tangent term.

Each batch contains four geometries. The schedule uses 64 one-step, 40 two-step and 24 four-step updates. Adam decays from 0.001 to 0.00006, with gradient norm clipped to 1. MAC states are float64 and the network is float32. Sharp training conditions span U ∈ [0.85, 1.15] and μ ∈ [0.001, 0.0022].

JM adds 0.003 times the mean relative squared tangent error, normalized separately for each sample and direction. Centered differences at ±0.01 perturb log μ, log U and geometry α along seeded random signs on fractional interface cells. Sharp 128² trajectories supply the state and both condition responses. A hard raster has no useful infinitesimal geometry derivative, so the α target uses a differentiable 128² porous solver with the same prolonged geometry. The loss differentiates through paired forward calls using first-order implicit adjoints.

### Full-field and probe sensitivities

The GPU cosine and norm ratio use the full space-time cell-velocity derivative with respect to log μ, compared with conservatively restricted sharp truth. Each fitted engine is evaluated at the same true conditions and coarse solid fractions, separately from its optimized estimate. Fixed-Init evaluates its blank starting state, so its tangent has a different evaluation point. A ratio of one means equal tangent norms.

The [local CPU replay](benchmarks/audit_v050.py) checks all 24 evaluations with eager PCG. The maximum absolute differences from GPU measurements were 4.90 × 10⁻⁶ for field cosine, 7.55 × 10⁻⁶ for norm ratio, 2.36 × 10⁻⁹ for velocity RMSE and 2.63 × 10⁻⁷ for curl RMSE. Replay uses the saved α maps rounded to seven decimals and the corresponding network checkpoints.

At the 24 native probe sites, the JM cosine falls from 0.882 to 0.753. A 0.1 change in log μ at fixed true geometry would produce a first-order RMS signal of roughly 0.00081–0.00141 across these cases, below the 0.002 per-component noise scale. Correlated responses across sites and times can still carry information. These local sensitivity scores alone cannot resolve ambiguity between geometry and viscosity.

| CPU probe comparison | Cosine | Norm ratio |
| --- | ---: | ---: |
| Fixed-Init | 0.0078 | 0.1513 |
| Fine PDE | 0.9072 | 0.6381 |
| Coarse PDE | 0.7894 | 0.4253 |
| PxD JM | 0.7530 | 0.7035 |
| PxD MSE | 0.4131 | 0.6898 |
| No SCF | 0.8081 | 0.7030 |

### Online and amortized costs

| Method | Four online | Labels | Training | Total | Per case |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed-Init | 0.41 | 0.00 | 0.00 | 0.41 | 0.10 |
| Fine PDE | 135.85 | 0.00 | 0.00 | 135.85 | 33.96 |
| Coarse PDE | 46.92 | 0.00 | 0.00 | 46.92 | 11.73 |
| PxD JM | 54.00 | 60.83 | 24.99 | 139.82 | 34.96 |
| PxD MSE | 53.97 | 27.09 | 18.61 | 99.67 | 24.92 |
| No SCF | 21.06 | 60.83 | 7.89 | 89.78 | 22.44 |

All times are seconds. Online timings include optimizer setup, trial-specific graph setup, Gauss–Newton trials and final evaluation. They exclude generating the test observations and scoring. Each model is charged its own state data and, where applicable, tangent labels as if trained separately. The measured run shares labels. The per-case column divides the standalone total by four. Fixed-Init time covers a single evaluation per case.

The 2.52× online speedup of JM over the fine PDE disappears at four cases after charging 27.09 s for state labels, 33.74 s for tangent labels and 24.99 s for training. The JM total is 139.82 s against 135.85 s for the fine PDE and 46.92 s for the coarse PDE. These single-run times include two projected IMEX stages per substep and extra condition trials. The 10.30 s V4 figure used a different integrator, initialization and optimizer, so it provides historical context only.

## 3 · Downstream sensing and independent noise

### A. Joint recovery from 50 far-wake frames

MUSCL reduced final probe MSE from 1.523 × 10⁻⁴ to 6.079 × 10⁻⁵ and improved IoU and strict wake curl RMSE. Both fits placed the disk too far upstream. Both recovered U to within 0.4%. **The inferred viscosity was less accurate with MUSCL** and its 76.23% error also exceeded the 45.45% error at initialization. Reduced numerical diffusion alone was insufficient here.

| Scheme | x | y | Radius | U | μ × 10³ | U % | μ % | IoU | Dice | Chamfer | Vel. | Curl | Div. | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| upwind | 0.27727 | 0.46037 | 0.07547 | 1.05395 | 1.27396 | 0.38 | 15.81 | 0.4783 | 0.6471 | 1.7873 | 0.01124 | 1.0921 | 3.20e-14 | 52.29 |
| muscl | 0.28306 | 0.45669 | 0.07978 | 1.04690 | 1.93852 | 0.30 | 76.23 | 0.5431 | 0.7039 | 1.5483 | 0.01492 | 0.8831 | 3.11e-14 | 57.53 |

The true disk has center (0.32, 0.46), radius 0.087, U = 1.05 and μ = 0.0011. Both runs start at (0.27, 0.51), radius 0.072, U = 0.92 and μ = 0.0016. The 16 probes use four x positions from 0.556 to 0.884 and four y positions from 0.349 to 0.593. Both schemes fit exactly the same σ = 0.002 measurements from a sharp **256² MUSCL** trajectory. One 64² observation interval of 0.30/64 contains eight fine steps. This gives 400 fine steps over 0.234375 time units.

The inverse changes only the conservative advection reconstruction. Both use IMEX-RK2, with eight updates on each prefix of 10, 25 and 50 observations. Geometry is a three-parameter disk, with initial Adam rate 0.012. Condition updates occur every second trial. Checkpointing in blocks of ten intervals preserves the full active time derivative. The window spans about 1.41 diameters of bulk travel. One transient on one disk cannot demonstrate unique parameter recovery or periodic shedding.

### B. How much shape information is present at initialization?

**Projection alone recovered more of each shape at every noise level.** Across σ, mean IoU ranged from 0.539 to 0.561 for the L and 0.908 to 0.911 for the pair at t = 0. With four dynamics snapshots, the ranges were 0.394–0.400 and 0.368–0.374. For the L, the projection estimate also showed greater variation at the highest noise level (SD 0.049). This supports a substantial role for the initial pressure field in this short-window problem.

| Body | σ | Data | IoU | Dice | Chamfer | Vel. | Curl | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 0.001 | dynamics | 0.3944 ± 0.0007 | 0.5657 ± 0.0008 | 4.2237 ± 0.0311 | 0.02053 ± 0.00007 | 1.5639 ± 0.0010 | 14.33 ± 0.02 |
| L | 0.001 | projection | 0.5598 ± 0.0037 | 0.7178 ± 0.0030 | 2.7350 ± 0.0621 | 0.03128 ± 0.00122 | 1.1075 ± 0.0152 | 1.83 ± 0.01 |
| L | 0.005 | dynamics | 0.3970 ± 0.0023 | 0.5684 ± 0.0024 | 4.1693 ± 0.0416 | 0.02051 ± 0.00025 | 1.5619 ± 0.0013 | 14.31 ± 0.05 |
| L | 0.005 | projection | 0.5609 ± 0.0085 | 0.7187 ± 0.0070 | 2.7815 ± 0.1297 | 0.03170 ± 0.00308 | 1.1710 ± 0.2499 | 1.81 ± 0.02 |
| L | 0.010 | dynamics | 0.3996 ± 0.0074 | 0.5710 ± 0.0076 | 4.2017 ± 0.0549 | 0.02084 ± 0.00071 | 1.5778 ± 0.0279 | 14.35 ± 0.03 |
| L | 0.010 | projection | 0.5392 ± 0.0487 | 0.6998 ± 0.0405 | 3.3308 ± 0.5992 | 0.03392 ± 0.00361 | 1.4598 ± 0.1869 | 1.83 ± 0.00 |
| twins | 0.001 | dynamics | 0.3681 ± 0.0030 | 0.5381 ± 0.0032 | 4.9176 ± 0.0416 | 0.01436 ± 0.00000 | 1.4514 ± 0.0001 | 14.28 ± 0.05 |
| twins | 0.001 | projection | 0.9114 ± 0.0063 | 0.9536 ± 0.0034 | 0.2393 ± 0.0216 | 0.00402 ± 0.00001 | 0.4853 ± 0.0020 | 1.70 ± 0.01 |
| twins | 0.005 | dynamics | 0.3715 ± 0.0057 | 0.5417 ± 0.0060 | 4.6978 ± 0.1657 | 0.01440 ± 0.00005 | 1.4514 ± 0.0007 | 14.32 ± 0.03 |
| twins | 0.005 | projection | 0.9082 ± 0.0055 | 0.9519 ± 0.0030 | 0.2582 ± 0.0185 | 0.00431 ± 0.00028 | 0.5011 ± 0.0042 | 1.73 ± 0.01 |
| twins | 0.010 | dynamics | 0.3739 ± 0.0019 | 0.5443 ± 0.0020 | 4.7622 ± 0.1062 | 0.01440 ± 0.00005 | 1.4530 ± 0.0019 | 14.59 ± 0.02 |
| twins | 0.010 | projection | 0.9096 ± 0.0152 | 0.9526 ± 0.0084 | 0.2471 ± 0.0535 | 0.00477 ± 0.00047 | 0.4719 ± 0.0073 | 1.71 ± 0.02 |

These are means ± one sample standard deviation across three independent Gaussian draws per shape and σ. The two acquisition modes use matched seeds. The [protocol](benchmarks/inverse_v050.py) uses sharp 256² data, 24 velocity probes, known U = 1 and μ = 0.0013, and 64 updates on a blank 64² logit field. The TV, area and maximum binarity weights are 0.08, 0.007 and 0.14. Projection uses only the weighted t = 0 field against one sharp initial snapshot. Dynamics uses four subsequent snapshots spaced by 0.15/64, four fine steps apart. Each method's wake errors are measured at its own observation times.

The controls use 48 and 192 scalar measurements respectively. Over the entire four-step window, the bulk flow travels just 0.6 coarse cells. Changes in overlap can reflect repeated projection, drag, diffusion and extra observations as well as advection. Three draws describe noise variation on these masks, with no estimate of uncertainty from geometry choice or training seed.

<details>
<summary>All 36 tomography fits</summary>

| Body | σ | Data | Seed | IoU | Dice | Chamfer | Vel. | Curl | Div. | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 0.001 | dynamics | 2126 | 0.3944 | 0.5657 | 4.2198 | 0.02049 | 1.5629 | 7.82e-14 | 14.32 |
| L | 0.001 | dynamics | 2127 | 0.3951 | 0.5664 | 4.1948 | 0.02050 | 1.5637 | 7.46e-14 | 14.32 |
| L | 0.001 | dynamics | 2128 | 0.3937 | 0.5649 | 4.2567 | 0.02061 | 1.5650 | 7.82e-14 | 14.35 |
| L | 0.001 | projection | 2126 | 0.5588 | 0.7169 | 2.7523 | 0.02990 | 1.1251 | 4.97e-14 | 1.82 |
| L | 0.001 | projection | 2127 | 0.5639 | 0.7211 | 2.6661 | 0.03222 | 1.0983 | 3.91e-14 | 1.84 |
| L | 0.001 | projection | 2128 | 0.5568 | 0.7153 | 2.7867 | 0.03173 | 1.0991 | 4.26e-14 | 1.82 |
| L | 0.005 | dynamics | 2129 | 0.3977 | 0.5691 | 4.1895 | 0.02074 | 1.5625 | 7.11e-14 | 14.35 |
| L | 0.005 | dynamics | 2130 | 0.3989 | 0.5703 | 4.1214 | 0.02024 | 1.5629 | 7.11e-14 | 14.33 |
| L | 0.005 | dynamics | 2131 | 0.3944 | 0.5657 | 4.1969 | 0.02056 | 1.5604 | 5.86e-14 | 14.25 |
| L | 0.005 | projection | 2129 | 0.5516 | 0.7110 | 2.9226 | 0.03462 | 1.4583 | 3.69e-14 | 1.83 |
| L | 0.005 | projection | 2130 | 0.5628 | 0.7203 | 2.7544 | 0.02848 | 1.0038 | 4.26e-14 | 1.80 |
| L | 0.005 | projection | 2131 | 0.5683 | 0.7247 | 2.6675 | 0.03200 | 1.0508 | 3.91e-14 | 1.80 |
| L | 0.010 | dynamics | 2132 | 0.4023 | 0.5737 | 4.1400 | 0.02051 | 1.5547 | 6.93e-14 | 14.32 |
| L | 0.010 | dynamics | 2133 | 0.3912 | 0.5624 | 4.2199 | 0.02036 | 1.6088 | 8.53e-14 | 14.37 |
| L | 0.010 | dynamics | 2134 | 0.4054 | 0.5769 | 4.2451 | 0.02166 | 1.5699 | 7.11e-14 | 14.35 |
| L | 0.010 | projection | 2132 | 0.5942 | 0.7455 | 2.6894 | 0.03027 | 1.2589 | 3.91e-14 | 1.82 |
| L | 0.010 | projection | 2133 | 0.5016 | 0.6681 | 3.8763 | 0.03401 | 1.6284 | 3.92e-14 | 1.83 |
| L | 0.010 | projection | 2134 | 0.5219 | 0.6858 | 3.4265 | 0.03749 | 1.4922 | 4.26e-14 | 1.83 |
| twins | 0.001 | dynamics | 2226 | 0.3646 | 0.5344 | 4.9656 | 0.01435 | 1.4514 | 3.91e-14 | 14.23 |
| twins | 0.001 | dynamics | 2227 | 0.3698 | 0.5399 | 4.8935 | 0.01435 | 1.4514 | 4.09e-14 | 14.30 |
| twins | 0.001 | dynamics | 2228 | 0.3698 | 0.5399 | 4.8935 | 0.01436 | 1.4515 | 4.97e-14 | 14.31 |
| twins | 0.001 | projection | 2226 | 0.9075 | 0.9515 | 0.2517 | 0.00403 | 0.4875 | 3.46e-14 | 1.70 |
| twins | 0.001 | projection | 2227 | 0.9186 | 0.9576 | 0.2143 | 0.00402 | 0.4847 | 3.45e-14 | 1.69 |
| twins | 0.001 | projection | 2228 | 0.9080 | 0.9518 | 0.2517 | 0.00402 | 0.4836 | 3.82e-14 | 1.71 |
| twins | 0.005 | dynamics | 2229 | 0.3704 | 0.5405 | 4.6965 | 0.01441 | 1.4509 | 4.20e-14 | 14.31 |
| twins | 0.005 | dynamics | 2230 | 0.3665 | 0.5364 | 4.8642 | 0.01434 | 1.4522 | 4.09e-14 | 14.34 |
| twins | 0.005 | dynamics | 2231 | 0.3777 | 0.5483 | 4.5327 | 0.01444 | 1.4513 | 4.26e-14 | 14.29 |
| twins | 0.005 | projection | 2229 | 0.9138 | 0.9550 | 0.2397 | 0.00421 | 0.5035 | 3.86e-14 | 1.74 |
| twins | 0.005 | projection | 2230 | 0.9080 | 0.9518 | 0.2582 | 0.00409 | 0.5036 | 3.57e-14 | 1.73 |
| twins | 0.005 | projection | 2231 | 0.9029 | 0.9489 | 0.2768 | 0.00463 | 0.4962 | 3.99e-14 | 1.74 |
| twins | 0.010 | dynamics | 2232 | 0.3750 | 0.5455 | 4.6401 | 0.01440 | 1.4520 | 4.35e-14 | 14.57 |
| twins | 0.010 | dynamics | 2233 | 0.3750 | 0.5455 | 4.8130 | 0.01436 | 1.4519 | 4.17e-14 | 14.60 |
| twins | 0.010 | dynamics | 2234 | 0.3717 | 0.5420 | 4.8333 | 0.01446 | 1.4552 | 3.91e-14 | 14.59 |
| twins | 0.010 | projection | 2232 | 0.9186 | 0.9576 | 0.2261 | 0.00531 | 0.4766 | 3.55e-14 | 1.73 |
| twins | 0.010 | projection | 2233 | 0.8920 | 0.9429 | 0.3079 | 0.00442 | 0.4756 | 3.91e-14 | 1.70 |
| twins | 0.010 | projection | 2234 | 0.9181 | 0.9573 | 0.2073 | 0.00458 | 0.4635 | 4.10e-14 | 1.70 |

</details>

![Far-wake vorticity, fitted disk and noise-dependent geometry scores](outputs/v050_muscl_long_horizon_and_noise.png)

**Figure 3.** (a) The 10th, 25th and 50th frames show truth and both fitted wakes. Gold dots mark the far probes. (b) Final disk fits, operating conditions, overlap, strict wake errors and synchronized time. (c) Purple dashed squares show projection only and teal circles show four steps. Error bars span ±1 sample SD. In Figures 2 and 3, x increases to the right and y upward. Navy indicates solid and gold outlines the true body. Blue and red denote negative and positive vorticity. Each figure uses a symmetric limit rounded up from its own 98th percentile of absolute reference vorticity.

## Numerical method and API

The [V5 dynamics](src/pxd_fluid_world/oracle_ns2d.py) separate three quantities. Geometry logits θ define occupancy χ = sigmoid(−θ) and α = 1 − 0.99χ. Physical drag κ = 10⁵χ³ is independent of time step. At each implicit stage the velocity response is 1/(1 + γ Δt κ), with γ = 1 − 1/√2 and Δt the actual substep. Harmonic averaging of stage α gives the response to arithmetic face drag. Initialization projects zero interior velocity with prescribed inflow using the geometry α. The threshold is χ ≥ 0.5 throughout V5.

The globally stiffly accurate ARS(2,2,2) update treats drag and pressure implicitly and viscosity, conservative MUSCL fluxes with smooth van Albada reconstruction, and the optional neural correction explicitly. Its implicit drag stability function tends to zero for infinite stiffness. The caller still needs a stable explicit step. The [manufactured tests](tests/test_v050_upgrades.py) measured interior Taylor–Green spatial order 1.815 for MUSCL versus 0.963 for upwind on 64² and 128² grids. Fixed-drag temporal self-convergence gave order 2.154 on a smooth 8² problem. These are smooth-field checks. Rasterized solid walls and inferred boundaries can converge differently.

Given a lifted provisional velocity f, face weights a, divergence D and gradient G, the projection solves (−DaG)p = −Df and returns f − aGp. The Sternheimer backward solves one adjoint pressure system and propagates both the coefficient and velocity derivatives. A trial builds one geometry plan for initialization and one stage plan for all substeps and checkpoint replays. Rebuild plans for each new α, even for a line search. [Solver tests](tests/test_v050_solver.py) compare cached and uncached solves, block checks and central differences. [V5 model tests](tests/test_v050_models.py) cover parameter matching, the tangent loss and input gradients. [Inversion tests](tests/test_v050_inverse.py) compare checkpointed and direct gradients.

### Local example

Install Python 3.10+ and run `python -m pip install -e ".[dev,figures]"`. The example differentiates a four-step rollout through both the initialization and the dynamics.

```python
import torch
import pxd_fluid_world as fw

torch.set_num_threads(1)
grid = fw.make_tube_domain(16, 16, lx=1)
speed = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
cond = fw.condition_vector(speed, 1.0, 0.0013, grid)
theta = torch.full((16, 16), 4.0, dtype=torch.float64, requires_grad=True)
alpha = fw.freeform_obstacle_alpha(theta, alpha_min=0.01)
cfg = fw.V5AssimilationConfig(dt=0.15/16, horizon_schedule=(4,), checkpoint_steps=2)
states = fw.rollout_v5(grid, alpha, cond, 4, cfg)
probes = fw.PhysicalProbeSpec(((0.41, 0.46), (0.65, 0.61)))
loss = probes.sample(states, grid).square().mean()
dtheta, dspeed = torch.autograd.grad(loss, (theta, speed))
print(dtheta.norm().item(), dspeed.item())
```

Pass `config=cfg` to `invert_long_horizon_vortex_4dvar(grid, probes, observations, config=cfg)` for joint fitting. Observations have shape (time, sites, 2). Pass a trained V5 model as `model` to use its closure. MAC components have trailing dimensions (nx+1, ny) and (nx, ny+1). Time sits immediately before space. The condition vector is [U, ρ, μ, Re, Lx, Ly]. The sharp oracle and sampling function default to MUSCL. The archived protocols explicitly select the legacy stencil, and the older porous configuration retains plug-flow initialization.

## Reproduce and verify

All experiments ran sequentially in **hpc-cluster job 328616** on node01 with one NVIDIA L40 and eight CPU slots. The executable was `/path/to/hpc_home/apps/mlip-gpu-env/bin/python` (Python 3.10.20, PyTorch 2.5.1+cu121, CUDA 12.1). The scheduler recorded 16 min 6 s from start to completion. The solver study took 68.62 s, the control matrix including training 441.14 s, the 50-frame comparison 154.86 s and the noise study 295.45 s. The `nvidia-smi` monitor checked at startup, every ten seconds and after each section. **100 samples** recorded zero other compute PIDs and zero query failures. Sampling can miss brief overlaps.

The [report checks](tests/test_v050_report.py) recompute overlap and condition errors, check train/test separation and paired data, and verify the timing and uncertainty summaries. Tables round measured values for readability. Full precision metrics, loss histories and seven-decimal field maps are in the GPU JSON.

For local verification from the repository root, run the following with the installed dev and figure dependencies. The smoke command uses small CPU grids and writes a separate report.

```powershell
$py = 'C:/Users/DELL/AppData/Local/Programs/Python/Python312/python.exe'
& $py -m pytest -q
& $py -m ruff check src tests scripts benchmarks
& $py benchmarks/run_v050_gpu_bench.py --fast-cpu
& $py scripts/render_v050_figures.py
```

[The launcher](benchmarks/run_gpu_v050.sh) requires a scheduled allocation. Only stage code, submit and monitor on hpc-cluster. The run creates its own trajectories. The local upload can be prepared from a committed checkout with LF line endings for the shell script.

```powershell
$remote = '/path/to/hpc_home/running/PxD_Fluid_World_v050'
$key = '~/.ssh/<HPC_SSH_KEY>'
$cluster = '<USER>@<HPC_HOST>'
New-Item -ItemType Directory -Force data
git archive --format=tar.gz -o data/v050_code.tar.gz HEAD src/pxd_fluid_world 'benchmarks/*.py' benchmarks/run_gpu_v050.sh
ssh -o BatchMode=yes -i $key $cluster "mkdir -p $remote"
scp -o BatchMode=yes -i $key data/v050_code.tar.gz "${cluster}:$remote/"
```

On hpc-cluster, check the scheduler's current L40 availability. The measured submission added `-m node01` to select the idle host shown at the time.

```sh
source /etc/profile
cd /path/to/hpc_home/running/PxD_Fluid_World_v050
tar -xzf v050_code.tar.gz
jhosts -l
jjobs -u all -q gpu
jsub -q gpu -gpgpu 1 -n 8 -J pxd_fluid_v050 -o run.out -e run.err bash benchmarks/run_gpu_v050.sh
```

After successful completion, retrieve the report, regenerate the three 600 dpi PNGs and optionally replay the matrix locally. Only the CPU replay needs the matching checkpoints, which stay outside Git along with generated data.

```powershell
scp -o BatchMode=yes -i $key "${cluster}:$remote/benchmarks/v050_gpu_benchmark.json" benchmarks/
& $py scripts/render_v050_figures.py
New-Item -ItemType Directory -Force checkpoints
scp -o BatchMode=yes -i $key "${cluster}:$remote/checkpoints/v050_*.pt" checkpoints/
& $py benchmarks/audit_v050.py
```
