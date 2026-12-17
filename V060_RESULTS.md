# PxD-Fluid-World 0.6.0

[GPU measurements](benchmarks/v060_gpu_benchmark.json) · [Upgrade specification](V060_UPGRADE_SPEC.md) · [v0.5 results and animations](V050_RESULTS.md) · [v0.4](V040_RESULTS.md) · [v0.3](V030_RESULTS.md) · [v0.2](V020_RESULTS.md)

Can a small network trained during a simulation cut the cost of implicit time stepping and its inverse problem? We measured how much work each initial guess saved and how much time it took to produce. All learned predictors start with empty histories. None see offline data, spin-up examples or another method's training samples.

- **Steady inlet.** On one NVIDIA L40, online ML reduced outer iterations by **16.7%** across 24 cylinder cases. The 1.270× solver-only speedup became **1.182×** after all predictor costs.
- **Changing inlet.** Online ML gave **1.077×** the speed of Prev. Freezing the network at the start of the shift gave 1.070×. Both recovered to full acceptance.
- **4D-Var.** Dual ML saved forward and adjoint iterations but lost to Prev-Trial on both grids. Its net speedup against Cold was **1.006× at 64²** and **0.975× at 128²**. Its largest relative gradient error was **3.95 × 10⁻¹⁵**.

Across both cylinder experiments and all strategies, the worst absolute differences from Prev were **1.56 × 10⁻¹⁰ in velocity** and **2.79 × 10⁻¹⁰ in pressure**. Maximum divergence was **3.33 × 10⁻¹⁴**. No solve needed a restart.

## 1 · Cylinder wake at large Courant numbers

Across **5,149 paired steps per strategy**, online ML needed 33,586 outer corrections against 40,339 for Prev. Including all online work reduced total wall time from 715.98 s to 605.98 s. The predictor saved time against Prev in all 24 cases. It was the fastest practical strategy in 20. Linear won three cases and XL won one. All 5,005 stationary proposals passed the safeguard. The oracle provides a diagnostic lower bound on solver work.

| Start | Outer/step | Fewer (%) | Solve (s) | Wall (s) | Classical | Effective | Wins vs Prev |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prev | 7.83 | 0.0 | 715.87 | 715.98 | 1.000 | 1.000 | 0 |
| Linear | 7.05 | 10.1 | 632.68 | 633.37 | 1.131 | 1.130 | 22 |
| XL | 7.70 | 1.7 | 697.44 | 698.59 | 1.026 | 1.025 | 19 |
| Online | 6.52 | 16.7 | 563.90 | 605.98 | 1.270 | 1.182 | 24 |
| Oracle | 0.00 | 100.0 | 4.87 | 4.99 | 146.854 | 143.479 | 24 |

Totals pool all steps across 24 cases. A win means lower end-to-end wall time in one case. **Classical** speedup divides Prev solver time by the method’s solver time. **Effective** speedup uses the same ratio of full wall times, including model construction, feature assembly, inference, graph capture for the predictor, replay storage, Adam updates, residual checks and fallback. Ratios above 1 favor the method. Each timing covers a single run. Small differences near parity may reflect measurement noise.

![Outer iterations and measured speedups by grid, Reynolds number and CFL, with cumulative time and break-even](outputs/v060_insitu_cfl_re_speedup.png)

The time traces show the 256×128, Re 100, CFL 5 case. Several integer-valued curves overlap. Online broke even after eight steps (0.16 cycles). The heatmap covers the full sweep. Positive time saved means that cumulative online wall time has fallen below Prev. We count the first step from which that advantage lasts through the end of the record. A dash indicates no sustained crossover or an inapplicable metric. Median online crossover was 12.5 steps or 0.24 cycles. In seven cases the measured lead began during warm-up, before any network proposal. Those early leads reflect timing variation. They cannot be attributed to learning.

### Online ML against Prev

Prev and Online are mean outer corrections per step. Acceptance divides accepted proposals by attempted proposals, excluding the six warm-up steps. The period T is the mean spacing of rising crossings of the wake signal’s mean, linearly interpolated between samples. The probe measures transverse velocity on the centerline two diameters downstream of the cylinder center. St = D / (T Δt U) with U = 1. Break-even cycles equal the break-even step divided by T.

| Grid | Re | CFL | Steps | Peak CFL | T (steps) | St | Prev | Online | Fewer (%) | Accept (%) | Classical | Effective | Break-even step | Cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128×64 | 50 | 1 | 323 | 1.00 | 137.99 | 0.229 | 6.00 | 4.50 | 24.9 | 100.0 | 1.404 | 1.111 | 151 | 1.09 |
| 128×64 | 50 | 3 | 120 | 3.01 | 46.30 | 0.228 | 8.01 | 6.53 | 18.4 | 100.0 | 1.405 | 1.311 | 6 | 0.13 |
| 128×64 | 50 | 5 | 120 | 5.03 | 28.02 | 0.226 | 9.16 | 8.12 | 11.4 | 100.0 | 1.276 | 1.193 | 2 | 0.07 |
| 128×64 | 50 | 10 | 120 | 10.01 | 14.68 | 0.216 | 11.96 | 10.28 | 14.0 | 100.0 | 1.190 | 1.134 | 14 | 0.95 |
| 128×64 | 100 | 1 | 326 | 1.00 | 139.57 | 0.262 | 6.91 | 5.24 | 24.2 | 100.0 | 1.414 | 1.278 | 1 | 0.01 |
| 128×64 | 100 | 3 | 120 | 3.01 | 46.88 | 0.260 | 9.01 | 8.06 | 10.5 | 100.0 | 1.147 | 1.080 | 12 | 0.26 |
| 128×64 | 100 | 5 | 120 | 5.01 | 28.48 | 0.257 | 10.90 | 9.69 | 11.1 | 100.0 | 1.175 | 1.105 | 15 | 0.53 |
| 128×64 | 100 | 10 | 120 | 9.92 | 14.96 | 0.244 | 13.98 | 12.38 | 11.5 | 100.0 | 1.184 | 1.141 | 3 | 0.20 |
| 128×64 | 150 | 1 | 332 | 1.00 | 141.55 | 0.279 | 7.00 | 5.65 | 19.3 | 100.0 | 1.366 | 1.239 | 58 | 0.41 |
| 128×64 | 150 | 3 | 120 | 3.01 | 47.62 | 0.276 | 9.88 | 8.79 | 11.0 | 100.0 | 1.254 | 1.187 | 39 | 0.82 |
| 128×64 | 150 | 5 | 120 | 5.02 | 28.99 | 0.272 | 11.55 | 10.65 | 7.8 | 100.0 | 1.131 | 1.079 | 27 | 0.93 |
| 128×64 | 150 | 10 | 120 | 9.90 | 15.31 | 0.257 | 15.47 | 14.16 | 8.5 | 100.0 | 1.097 | 1.057 | 1 | 0.07 |
| 256×128 | 50 | 1 | 614 | 1.00 | 266.84 | 0.235 | 5.00 | 3.73 | 25.4 | 100.0 | 1.504 | 1.348 | 9 | 0.03 |
| 256×128 | 50 | 3 | 205 | 3.01 | 89.09 | 0.234 | 7.00 | 5.47 | 21.9 | 100.0 | 1.362 | 1.265 | 9 | 0.10 |
| 256×128 | 50 | 5 | 123 | 5.01 | 53.62 | 0.234 | 8.01 | 6.68 | 16.5 | 100.0 | 1.286 | 1.218 | 13 | 0.24 |
| 256×128 | 50 | 10 | 120 | 10.03 | 27.13 | 0.231 | 10.02 | 9.04 | 9.7 | 100.0 | 1.162 | 1.114 | 5 | 0.18 |
| 256×128 | 100 | 1 | 578 | 1.00 | 251.94 | 0.273 | 6.00 | 4.43 | 26.2 | 100.0 | 1.474 | 1.342 | 59 | 0.23 |
| 256×128 | 100 | 3 | 193 | 3.00 | 84.19 | 0.272 | 8.01 | 6.61 | 17.4 | 100.0 | 1.307 | 1.229 | 9 | 0.11 |
| 256×128 | 100 | 5 | 120 | 5.00 | 50.77 | 0.271 | 9.01 | 8.16 | 9.4 | 100.0 | 1.181 | 1.129 | 8 | 0.16 |
| 256×128 | 100 | 10 | 120 | 9.98 | 25.83 | 0.266 | 11.02 | 10.22 | 7.3 | 100.0 | 1.065 | 1.029 | 40 | 1.55 |
| 256×128 | 150 | 1 | 581 | 1.00 | 253.44 | 0.289 | 6.00 | 4.83 | 19.5 | 100.0 | 1.323 | 1.213 | 83 | 0.33 |
| 256×128 | 150 | 3 | 194 | 3.01 | 84.78 | 0.288 | 8.25 | 7.11 | 13.8 | 100.0 | 1.195 | 1.131 | 57 | 0.67 |
| 256×128 | 150 | 5 | 120 | 5.01 | 51.11 | 0.287 | 9.93 | 8.57 | 13.7 | 100.0 | 1.126 | 1.076 | 68 | 1.33 |
| 256×128 | 150 | 10 | 120 | 9.98 | 26.10 | 0.281 | 12.03 | 11.07 | 8.0 | 100.0 | 1.077 | 1.041 | 5 | 0.19 |

<details>
<summary>All five initial guesses, with paired error maxima and wall times</summary>

**Prev** uses the previous converged velocity and pressure. **Linear** extrapolates the last two states. **XL** updates a separate `XLSCFState` for each MAC component and pressure with ω² = 1.6. **Online** uses the guarded neural estimate. **Oracle** receives the already converged current solution, so it pays only for the initial check. Its apparent speedup is a diagnostic ceiling. No deployable predictor has this information.

| Grid | Re | CFL | Start | Outer/step | Fewer (%) | Accept (%) | Max Δu | Max Δp | Solve (s) | Wall (s) | Classical | Effective | Step | Cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128×64 | 50 | 1 | Prev | 6.00 | 0.0 | – | 0 | 0 | 25.563 | 25.569 | 1.000 | 1.000 | – | – |
| 128×64 | 50 | 1 | Linear | 5.00 | 16.6 | – | 7.71e-12 | 2.77e-11 | 22.257 | 22.298 | 1.149 | 1.147 | 2 | 0.01 |
| 128×64 | 50 | 1 | XL | 5.89 | 1.8 | – | 1.63e-11 | 5.89e-11 | 26.113 | 26.163 | 0.979 | 0.977 | – | – |
| 128×64 | 50 | 1 | Online | 4.50 | 24.9 | 100.0 | 9.67e-12 | 6.34e-11 | 18.201 | 23.005 | 1.404 | 1.111 | 151 | 1.09 |
| 128×64 | 50 | 1 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.320 | 0.326 | 79.899 | 78.404 | 1 | 0.01 |
| 128×64 | 50 | 3 | Prev | 8.01 | 0.0 | – | 0 | 0 | 13.967 | 13.969 | 1.000 | 1.000 | – | – |
| 128×64 | 50 | 3 | Linear | 7.02 | 12.4 | – | 2.05e-11 | 7.74e-11 | 12.292 | 12.303 | 1.136 | 1.135 | 1 | 0.02 |
| 128×64 | 50 | 3 | XL | 7.83 | 2.3 | – | 2.68e-11 | 1.03e-10 | 13.601 | 13.636 | 1.027 | 1.024 | 36 | 0.78 |
| 128×64 | 50 | 3 | Online | 6.53 | 18.4 | 100.0 | 3.81e-11 | 9.41e-11 | 9.943 | 10.658 | 1.405 | 1.311 | 6 | 0.13 |
| 128×64 | 50 | 3 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.069 | 0.071 | 201.680 | 195.842 | 1 | 0.02 |
| 128×64 | 50 | 5 | Prev | 9.16 | 0.0 | – | 0 | 0 | 16.490 | 16.493 | 1.000 | 1.000 | – | – |
| 128×64 | 50 | 5 | Linear | 9.01 | 1.6 | – | 2.60e-11 | 1.02e-10 | 15.809 | 15.825 | 1.043 | 1.042 | 3 | 0.11 |
| 128×64 | 50 | 5 | XL | 9.00 | 1.7 | – | 4.37e-11 | 1.62e-10 | 15.727 | 15.746 | 1.048 | 1.047 | 2 | 0.07 |
| 128×64 | 50 | 5 | Online | 8.12 | 11.4 | 100.0 | 4.40e-11 | 1.16e-10 | 12.925 | 13.822 | 1.276 | 1.193 | 2 | 0.07 |
| 128×64 | 50 | 5 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.109 | 0.111 | 151.861 | 148.591 | 1 | 0.04 |
| 128×64 | 50 | 10 | Prev | 11.96 | 0.0 | – | 0 | 0 | 22.000 | 22.002 | 1.000 | 1.000 | – | – |
| 128×64 | 50 | 10 | Linear | 11.02 | 7.9 | – | 6.21e-11 | 5.96e-11 | 20.546 | 20.556 | 1.071 | 1.070 | 12 | 0.82 |
| 128×64 | 50 | 10 | XL | 11.68 | 2.4 | – | 7.35e-11 | 1.35e-10 | 21.754 | 21.771 | 1.011 | 1.011 | 1 | 0.07 |
| 128×64 | 50 | 10 | Online | 10.28 | 14.0 | 100.0 | 8.35e-11 | 9.31e-11 | 18.492 | 19.407 | 1.190 | 1.134 | 14 | 0.95 |
| 128×64 | 50 | 10 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.085 | 0.087 | 259.519 | 252.987 | 1 | 0.07 |
| 128×64 | 100 | 1 | Prev | 6.91 | 0.0 | – | 0 | 0 | 31.581 | 31.588 | 1.000 | 1.000 | – | – |
| 128×64 | 100 | 1 | Linear | 6.00 | 13.2 | – | 1.40e-11 | 6.73e-11 | 25.880 | 25.941 | 1.220 | 1.218 | 1 | 0.01 |
| 128×64 | 100 | 1 | XL | 6.52 | 5.7 | – | 1.79e-11 | 1.36e-10 | 30.088 | 30.164 | 1.050 | 1.047 | 1 | 0.01 |
| 128×64 | 100 | 1 | Online | 5.24 | 24.2 | 100.0 | 1.65e-11 | 9.89e-11 | 22.338 | 24.723 | 1.414 | 1.278 | 1 | 0.01 |
| 128×64 | 100 | 1 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.301 | 0.307 | 104.979 | 102.945 | 1 | 0.01 |
| 128×64 | 100 | 3 | Prev | 9.01 | 0.0 | – | 0 | 0 | 15.904 | 15.907 | 1.000 | 1.000 | – | – |
| 128×64 | 100 | 3 | Linear | 8.50 | 5.6 | – | 2.73e-11 | 1.00e-10 | 14.816 | 14.835 | 1.073 | 1.072 | 13 | 0.28 |
| 128×64 | 100 | 3 | XL | 8.94 | 0.7 | – | 3.74e-11 | 1.50e-10 | 14.427 | 14.458 | 1.102 | 1.100 | 48 | 1.02 |
| 128×64 | 100 | 3 | Online | 8.06 | 10.5 | 100.0 | 3.16e-11 | 9.93e-11 | 13.866 | 14.727 | 1.147 | 1.080 | 12 | 0.26 |
| 128×64 | 100 | 3 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.104 | 0.107 | 152.410 | 149.181 | 1 | 0.02 |
| 128×64 | 100 | 5 | Prev | 10.90 | 0.0 | – | 0 | 0 | 19.814 | 19.817 | 1.000 | 1.000 | – | – |
| 128×64 | 100 | 5 | Linear | 10.01 | 8.2 | – | 4.96e-11 | 1.11e-10 | 18.094 | 18.110 | 1.095 | 1.094 | 8 | 0.28 |
| 128×64 | 100 | 5 | XL | 10.72 | 1.7 | – | 6.40e-11 | 1.15e-10 | 18.085 | 18.116 | 1.096 | 1.094 | 18 | 0.63 |
| 128×64 | 100 | 5 | Online | 9.69 | 11.1 | 100.0 | 7.78e-11 | 1.32e-10 | 16.866 | 17.933 | 1.175 | 1.105 | 15 | 0.53 |
| 128×64 | 100 | 5 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.077 | 0.079 | 257.717 | 250.109 | 1 | 0.04 |
| 128×64 | 100 | 10 | Prev | 13.98 | 0.0 | – | 0 | 0 | 25.734 | 25.736 | 1.000 | 1.000 | – | – |
| 128×64 | 100 | 10 | Linear | 13.43 | 3.9 | – | 7.01e-11 | 1.19e-10 | 24.762 | 24.786 | 1.039 | 1.038 | 1 | 0.07 |
| 128×64 | 100 | 10 | XL | 13.71 | 2.0 | – | 1.56e-10 | 2.11e-10 | 26.308 | 26.340 | 0.978 | 0.977 | – | – |
| 128×64 | 100 | 10 | Online | 12.38 | 11.5 | 100.0 | 1.13e-10 | 1.75e-10 | 21.727 | 22.561 | 1.184 | 1.141 | 3 | 0.20 |
| 128×64 | 100 | 10 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.118 | 0.120 | 218.517 | 213.588 | 1 | 0.07 |
| 128×64 | 150 | 1 | Prev | 7.00 | 0.0 | – | 0 | 0 | 33.606 | 33.614 | 1.000 | 1.000 | – | – |
| 128×64 | 150 | 1 | Linear | 6.01 | 14.2 | – | 5.52e-12 | 3.85e-11 | 26.444 | 26.503 | 1.271 | 1.268 | 17 | 0.12 |
| 128×64 | 150 | 1 | XL | 6.87 | 1.9 | – | 1.38e-11 | 9.87e-11 | 32.890 | 32.973 | 1.022 | 1.019 | 158 | 1.12 |
| 128×64 | 150 | 1 | Online | 5.65 | 19.3 | 100.0 | 1.13e-11 | 1.03e-10 | 24.604 | 27.136 | 1.366 | 1.239 | 58 | 0.41 |
| 128×64 | 150 | 1 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.190 | 0.195 | 176.893 | 172.091 | 1 | 0.01 |
| 128×64 | 150 | 3 | Prev | 9.88 | 0.0 | – | 0 | 0 | 17.239 | 17.241 | 1.000 | 1.000 | – | – |
| 128×64 | 150 | 3 | Linear | 9.02 | 8.7 | – | 2.48e-11 | 1.11e-10 | 15.904 | 15.916 | 1.084 | 1.083 | 27 | 0.57 |
| 128×64 | 150 | 3 | XL | 9.53 | 3.5 | – | 5.28e-11 | 2.43e-10 | 16.991 | 17.037 | 1.015 | 1.012 | 93 | 1.95 |
| 128×64 | 150 | 3 | Online | 8.79 | 11.0 | 100.0 | 3.12e-11 | 1.17e-10 | 13.747 | 14.524 | 1.254 | 1.187 | 39 | 0.82 |
| 128×64 | 150 | 3 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.113 | 0.115 | 152.351 | 149.440 | 1 | 0.02 |
| 128×64 | 150 | 5 | Prev | 11.55 | 0.0 | – | 0 | 0 | 21.067 | 21.070 | 1.000 | 1.000 | – | – |
| 128×64 | 150 | 5 | Linear | 11.02 | 4.6 | – | 6.28e-11 | 1.46e-10 | 19.934 | 19.954 | 1.057 | 1.056 | 16 | 0.55 |
| 128×64 | 150 | 5 | XL | 11.40 | 1.3 | – | 7.70e-11 | 1.82e-10 | 19.668 | 19.685 | 1.071 | 1.070 | 41 | 1.41 |
| 128×64 | 150 | 5 | Online | 10.65 | 7.8 | 100.0 | 5.29e-11 | 1.35e-10 | 18.620 | 19.521 | 1.131 | 1.079 | 27 | 0.93 |
| 128×64 | 150 | 5 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.145 | 0.148 | 145.181 | 142.782 | 1 | 0.03 |
| 128×64 | 150 | 10 | Prev | 15.47 | 0.0 | – | 0 | 0 | 28.587 | 28.589 | 1.000 | 1.000 | – | – |
| 128×64 | 150 | 10 | Linear | 15.03 | 2.9 | – | 5.87e-11 | 1.19e-10 | 28.554 | 28.573 | 1.001 | 1.001 | 88 | 5.75 |
| 128×64 | 150 | 10 | XL | 15.38 | 0.6 | – | 1.17e-10 | 2.79e-10 | 27.694 | 27.738 | 1.032 | 1.031 | 109 | 7.12 |
| 128×64 | 150 | 10 | Online | 14.16 | 8.5 | 100.0 | 1.14e-10 | 1.52e-10 | 26.056 | 27.036 | 1.097 | 1.057 | 1 | 0.07 |
| 128×64 | 150 | 10 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.125 | 0.128 | 228.755 | 224.132 | 1 | 0.07 |
| 256×128 | 50 | 1 | Prev | 5.00 | 0.0 | – | 0 | 0 | 59.801 | 59.813 | 1.000 | 1.000 | – | – |
| 256×128 | 50 | 1 | Linear | 4.00 | 20.0 | – | 8.42e-12 | 5.83e-11 | 46.268 | 46.360 | 1.292 | 1.290 | 8 | 0.03 |
| 256×128 | 50 | 1 | XL | 4.97 | 0.6 | – | 1.21e-11 | 1.22e-10 | 58.787 | 58.967 | 1.017 | 1.014 | 384 | 1.44 |
| 256×128 | 50 | 1 | Online | 3.73 | 25.4 | 100.0 | 1.18e-11 | 1.60e-10 | 39.765 | 44.386 | 1.504 | 1.348 | 9 | 0.03 |
| 256×128 | 50 | 1 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.566 | 0.576 | 105.700 | 103.815 | 1 | 0.00 |
| 256×128 | 50 | 3 | Prev | 7.00 | 0.0 | – | 0 | 0 | 29.630 | 29.634 | 1.000 | 1.000 | – | – |
| 256×128 | 50 | 3 | Linear | 6.01 | 14.2 | – | 5.37e-12 | 3.43e-11 | 24.476 | 24.494 | 1.211 | 1.210 | 1 | 0.01 |
| 256×128 | 50 | 3 | XL | 6.76 | 3.6 | – | 2.13e-11 | 1.55e-10 | 27.190 | 27.230 | 1.090 | 1.088 | 1 | 0.01 |
| 256×128 | 50 | 3 | Online | 5.47 | 21.9 | 100.0 | 1.55e-11 | 8.35e-11 | 21.753 | 23.435 | 1.362 | 1.265 | 9 | 0.10 |
| 256×128 | 50 | 3 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.245 | 0.248 | 121.045 | 119.266 | 1 | 0.01 |
| 256×128 | 50 | 5 | Prev | 8.01 | 0.0 | – | 0 | 0 | 19.872 | 19.874 | 1.000 | 1.000 | – | – |
| 256×128 | 50 | 5 | Linear | 7.02 | 12.4 | – | 9.97e-12 | 6.15e-11 | 17.911 | 17.922 | 1.109 | 1.109 | 4 | 0.07 |
| 256×128 | 50 | 5 | XL | 7.91 | 1.2 | – | 1.75e-11 | 5.94e-11 | 20.420 | 20.439 | 0.973 | 0.972 | – | – |
| 256×128 | 50 | 5 | Online | 6.68 | 16.5 | 100.0 | 2.10e-11 | 1.08e-10 | 15.450 | 16.316 | 1.286 | 1.218 | 13 | 0.24 |
| 256×128 | 50 | 5 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.123 | 0.125 | 161.527 | 158.713 | 1 | 0.02 |
| 256×128 | 50 | 10 | Prev | 10.02 | 0.0 | – | 0 | 0 | 26.880 | 26.882 | 1.000 | 1.000 | – | – |
| 256×128 | 50 | 10 | Linear | 9.85 | 1.7 | – | 2.74e-11 | 7.46e-11 | 25.356 | 25.366 | 1.060 | 1.060 | 1 | 0.04 |
| 256×128 | 50 | 10 | XL | 9.96 | 0.6 | – | 4.61e-11 | 1.22e-10 | 25.055 | 25.073 | 1.073 | 1.072 | 1 | 0.04 |
| 256×128 | 50 | 10 | Online | 9.04 | 9.7 | 100.0 | 4.48e-11 | 1.40e-10 | 23.129 | 24.125 | 1.162 | 1.114 | 5 | 0.18 |
| 256×128 | 50 | 10 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.142 | 0.144 | 189.282 | 186.229 | 1 | 0.04 |
| 256×128 | 100 | 1 | Prev | 6.00 | 0.0 | – | 0 | 0 | 67.729 | 67.741 | 1.000 | 1.000 | – | – |
| 256×128 | 100 | 1 | Linear | 5.00 | 16.6 | – | 4.96e-12 | 2.28e-11 | 54.504 | 54.557 | 1.243 | 1.242 | 24 | 0.10 |
| 256×128 | 100 | 1 | XL | 5.93 | 1.2 | – | 1.35e-11 | 6.29e-11 | 66.586 | 66.716 | 1.017 | 1.015 | 415 | 1.65 |
| 256×128 | 100 | 1 | Online | 4.43 | 26.2 | 100.0 | 1.15e-11 | 9.98e-11 | 45.960 | 50.495 | 1.474 | 1.342 | 59 | 0.23 |
| 256×128 | 100 | 1 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.579 | 0.589 | 117.010 | 115.066 | 1 | 0.00 |
| 256×128 | 100 | 3 | Prev | 8.01 | 0.0 | – | 0 | 0 | 32.846 | 32.850 | 1.000 | 1.000 | – | – |
| 256×128 | 100 | 3 | Linear | 7.01 | 12.4 | – | 9.62e-12 | 4.00e-11 | 25.889 | 25.915 | 1.269 | 1.268 | 4 | 0.05 |
| 256×128 | 100 | 3 | XL | 7.91 | 1.2 | – | 1.97e-11 | 8.41e-11 | 32.302 | 32.341 | 1.017 | 1.016 | 26 | 0.31 |
| 256×128 | 100 | 3 | Online | 6.61 | 17.4 | 100.0 | 3.10e-11 | 1.31e-10 | 25.132 | 26.727 | 1.307 | 1.229 | 9 | 0.11 |
| 256×128 | 100 | 3 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.184 | 0.187 | 178.931 | 175.651 | 1 | 0.01 |
| 256×128 | 100 | 5 | Prev | 9.01 | 0.0 | – | 0 | 0 | 23.387 | 23.390 | 1.000 | 1.000 | – | – |
| 256×128 | 100 | 5 | Linear | 8.72 | 3.1 | – | 2.49e-11 | 9.68e-11 | 21.766 | 21.796 | 1.074 | 1.073 | 4 | 0.08 |
| 256×128 | 100 | 5 | XL | 8.98 | 0.3 | – | 2.44e-11 | 7.35e-11 | 21.641 | 21.671 | 1.081 | 1.079 | 22 | 0.43 |
| 256×128 | 100 | 5 | Online | 8.16 | 9.4 | 100.0 | 2.48e-11 | 9.91e-11 | 19.810 | 20.724 | 1.181 | 1.129 | 8 | 0.16 |
| 256×128 | 100 | 5 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.108 | 0.111 | 216.484 | 211.608 | 1 | 0.02 |
| 256×128 | 100 | 10 | Prev | 11.02 | 0.0 | – | 0 | 0 | 28.304 | 28.307 | 1.000 | 1.000 | – | – |
| 256×128 | 100 | 10 | Linear | 11.02 | 0.0 | – | 2.24e-11 | 5.60e-11 | 28.455 | 28.466 | 0.995 | 0.994 | – | – |
| 256×128 | 100 | 10 | XL | 11.01 | 0.1 | – | 5.11e-11 | 1.11e-10 | 29.130 | 29.150 | 0.972 | 0.971 | – | – |
| 256×128 | 100 | 10 | Online | 10.22 | 7.3 | 100.0 | 4.16e-11 | 7.64e-11 | 26.568 | 27.502 | 1.065 | 1.029 | 40 | 1.55 |
| 256×128 | 100 | 10 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.127 | 0.130 | 222.046 | 217.633 | 1 | 0.04 |
| 256×128 | 150 | 1 | Prev | 6.00 | 0.0 | – | 0 | 0 | 68.130 | 68.146 | 1.000 | 1.000 | – | – |
| 256×128 | 150 | 1 | Linear | 5.24 | 12.7 | – | 1.41e-11 | 8.19e-11 | 57.862 | 57.946 | 1.177 | 1.176 | 52 | 0.21 |
| 256×128 | 150 | 1 | XL | 5.98 | 0.4 | – | 1.40e-11 | 8.65e-11 | 67.006 | 67.111 | 1.017 | 1.015 | 544 | 2.15 |
| 256×128 | 150 | 1 | Online | 4.83 | 19.5 | 100.0 | 1.59e-11 | 2.19e-10 | 51.486 | 56.184 | 1.323 | 1.213 | 83 | 0.33 |
| 256×128 | 150 | 1 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.582 | 0.605 | 117.135 | 112.701 | 1 | 0.00 |
| 256×128 | 150 | 3 | Prev | 8.25 | 0.0 | – | 0 | 0 | 32.772 | 32.775 | 1.000 | 1.000 | – | – |
| 256×128 | 150 | 3 | Linear | 7.93 | 3.8 | – | 2.67e-11 | 9.49e-11 | 30.781 | 30.812 | 1.065 | 1.064 | 71 | 0.84 |
| 256×128 | 150 | 3 | XL | 7.97 | 3.3 | – | 5.15e-11 | 1.76e-10 | 31.717 | 31.762 | 1.033 | 1.032 | 39 | 0.46 |
| 256×128 | 150 | 3 | Online | 7.11 | 13.8 | 100.0 | 2.66e-11 | 1.30e-10 | 27.414 | 28.986 | 1.195 | 1.131 | 57 | 0.67 |
| 256×128 | 150 | 3 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.267 | 0.279 | 122.591 | 117.608 | 1 | 0.01 |
| 256×128 | 150 | 5 | Prev | 9.93 | 0.0 | – | 0 | 0 | 24.465 | 24.467 | 1.000 | 1.000 | – | – |
| 256×128 | 150 | 5 | Linear | 9.02 | 9.2 | – | 3.59e-11 | 1.05e-10 | 22.851 | 22.862 | 1.071 | 1.070 | 59 | 1.15 |
| 256×128 | 150 | 5 | XL | 9.48 | 4.5 | – | 6.04e-11 | 1.50e-10 | 23.433 | 23.452 | 1.044 | 1.043 | 75 | 1.47 |
| 256×128 | 150 | 5 | Online | 8.57 | 13.7 | 100.0 | 4.39e-11 | 1.54e-10 | 21.736 | 22.748 | 1.126 | 1.076 | 68 | 1.33 |
| 256×128 | 150 | 5 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.076 | 0.078 | 321.328 | 312.726 | 1 | 0.02 |
| 256×128 | 150 | 10 | Prev | 12.03 | 0.0 | – | 0 | 0 | 30.500 | 30.502 | 1.000 | 1.000 | – | – |
| 256×128 | 150 | 10 | Linear | 11.75 | 2.3 | – | 6.28e-11 | 1.28e-10 | 31.266 | 31.277 | 0.975 | 0.975 | – | – |
| 256×128 | 150 | 10 | XL | 11.98 | 0.3 | – | 7.05e-11 | 1.38e-10 | 30.824 | 30.856 | 0.989 | 0.989 | – | – |
| 256×128 | 150 | 10 | Online | 11.07 | 8.0 | 100.0 | 9.65e-11 | 1.38e-10 | 28.310 | 29.299 | 1.077 | 1.041 | 5 | 0.19 |
| 256×128 | 150 | 10 | Oracle | 0.00 | 100.0 | – | 0 | 0 | 0.121 | 0.124 | 253.110 | 246.808 | 1 | 0.04 |

</details>

### What the solver checks

[The implicit MAC solver](src/pxd_fluid_world/implicit_pimple.py) evolves double-precision staggered velocities and kinematic pressure. One backward Euler step starts each trajectory, followed by BDF2. The face stencil uses centered advection with 1% donor-cell blending, central diffusion, no-slip reflection at walls, a prescribed inlet and a zero-pressure outlet. A pressure predictor uses separable rectangular modes with a low-rank correction for missing cylinder faces. Each Picard iteration applies 24 Chebyshev momentum iterations, projects the provisional flux with a cached [multigrid SCF](src/pxd_fluid_world/elliptic_scf.py), then combines up to 12 recent corrections by residual minimization. The V-cycle uses two smoothing sweeps on each side and checks PCG convergence every four iterations.

Every method must reach momentum and continuity infinity norms at or below 10⁻¹⁰ and 5 × 10⁻¹² within 100 outer corrections. The benchmark takes both BDF history fields from the reference trajectory so each strategy solves the same nonlinear system. Each uses its own converged states for prediction and learning. The maximum errors compare these paired solves. [Separate CPU tests](tests/test_v060_insitu.py) also advance independent histories at CFL 5 and 10. The checks establish numerical agreement on these problems. They do not prove uniqueness for arbitrary initial conditions.

The channel has square cells of side one, cylinder center (L/4, H/2), D = 12 or 24 cells, and a parabolic inlet normalized to unit mean. Viscosity is D/Re. A single transverse pulse seeds the wake. Unforced development lasts 40 D/U with the inlet maintained. The measured run starts from this developed field with a fresh predictor. Target CFL fixes Δt using the peak cell-centered |u| + |v| over the latter half of spin-up. The flow then evolves freely, so peak CFL can differ from the target. The run lasts at least 120 steps and covers at least 2.25 **spin-up** periods by design. For targets 1, 3, 5 and 10 the measured peaks spanned 1.001–1.005, 3.004–3.013, 5.004–5.025 and 9.900–10.030, respectively. These are measurements on confined, stair-stepped cylinders. The probe shows repeated oscillations. Its amplitude still grows in some low-Re records. Periods and break-even times are empirical estimates for the sampled windows.

### Learning and overhead

[The predictor](src/pxd_fluid_world/insitu_predictor.py) has 1,524 float32 parameters. A 3×3 convolution with 16 channels, SiLU and a 1×1 head learn two coefficients for each of velocity and pressure. Inputs contain the latest velocity, two increments each of velocity and pressure, the fluid mask and the inlet change. Pressure coefficients are local. Averaging the velocity coefficients before combining double-precision MAC increments preserves the discrete divergence of the history for a fixed inlet. An inlet change adds a proportional lift before enforcing the new boundary fluxes.

The network starts from a temporal extrapolation. From step six onward, one Adam update per converged step uses the newest target and a rotating prior sample from a 32-entry ring, with learning rate 0.008 and seed 606. A finite proposal passes only if its momentum residual is at most 98% of Prev’s and its continuity residual is at most max(Prev continuity, 10⁻¹¹). A rejection uses Prev. Both residuals are evaluated on the current coupled equations.

Synchronized times in milliseconds include host work. The first two inference columns cover attempted proposals, including capture. Per-step means include the warm-up. Full wall time also includes predictor construction and other work outside the three timers.

| Grid | Proposals | Median infer | Mean infer | Infer/step | Guard/step | Train/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128×64 | 1989 | 0.217 | 0.301 | 0.299 | 1.224 | 6.843 |
| 256×128 | 3016 | 0.250 | 0.296 | 0.296 | 1.346 | 6.077 |

Both medians were below the 0.3 ms inference target. The coarse-grid proposal mean was 0.301 ms including capture, and the 95th percentiles were 0.429 and 0.474 ms. The target was not met on every call. Training accounted for 32.87 s of the 42.08 s difference between online solver and wall times, followed by safeguards at 6.68 s and inference at 1.53 s.

## 2 · Changing the inlet

The 128×64 case starts at Re 80. The mean inlet speed is 1 through step 50. It ramps over five steps toward a level of 1.60 with a sinusoidal variation of amplitude 0.12 and period 24 steps. The fixed timestep uses target CFL 5 at the peak commanded speed. Frozen stops training after step 50 while still updating its input history and running the same safeguard. Online continues training.

With Δt = 1.0011 the measured peak CFL was 5.16 and peak Re was 137.6. The safeguard rejected 8 of 16 Online proposals and 7 of 16 Frozen proposals during the transition. Both recovered to 100% acceptance. Online needed 10.09 corrections per step after the shift versus 10.30 for Frozen. Its full-run advantage over Frozen was just 0.10 s, or about 0.6%. A single run does not establish a reliable benefit from continued training.

Triples give the values **before / during / after** the shift, for steps 1–50, 51–66 and 67–120. Error maxima and the last four columns cover all 120 steps.

| Start | Outer/step | Accept (%) | Effective by phase | Max Δu | Max Δp | Solve (s) | Wall (s) | Classical | Effective |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prev | 8.90 / 11.19 / 11.33 | – / – / – | 1.000 / 1.000 / 1.000 | 0 | 0 | 18.244 | 18.247 | 1.000 | 1.000 |
| XL | 8.66 / 11.31 / 11.41 | – / – / – | 1.040 / 0.989 / 1.112 | 5.29e-11 | 1.51e-10 | 17.093 | 17.124 | 1.067 | 1.066 |
| Frozen | 7.90 / 10.69 / 10.30 | 100.0 / 56.2 / 100.0 | 1.081 / 1.035 / 1.074 | 3.70e-11 | 1.28e-10 | 16.498 | 17.049 | 1.106 | 1.070 |
| Online | 7.90 / 10.69 / 10.09 | 100.0 / 50.0 / 100.0 | 1.085 / 1.037 / 1.083 | 4.24e-11 | 1.47e-10 | 16.047 | 16.949 | 1.137 | 1.077 |

![Inlet speed, outer corrections, trailing acceptance and paired wake vorticity](outputs/v060_nonstationary_adaptation.png)

Shading marks the transition window. Acceptance uses the last five proposals. Both final vorticity maps use the same color limits and show the solid in dark blue. The JSON stores the maps to seven decimal places and computes the error maxima from the original double-precision fields.

## 3 · Dual forward and Sternheimer adjoint acceleration

**Prev-Trial beat Dual ML on both grids.** Prev-Trial was fastest at 64² (8.761 s) and XL was fastest at 128² (13.674 s). Dual ML reduced adjoint PCG counts by 12.5% and 14.1%, respectively. Prediction, training and checks added 24.63 and 23.34 ms per trial. A lower iteration count can still consume the same number of four-iteration PCG blocks. The Cold objective fell from 291.75 to 2.74 at 64² and from 207.86 to 1.36 at 128².

Each row totals 40 Adam trials. The reference is Cold. Prev reuses the last trial’s converged impulses. XL extrapolates the same per-stage histories with ω² = 1. Forward counts include flux refinement. Both acceptance percentages use attempted proposals. The error is the largest relative gradient discrepancy ‖g − g_cold‖₂ / ‖g_cold‖₂ over all trials.

| Grid | Start | Fwd | Fewer (%) | Accept (%) | Adj | Fewer (%) | Accept (%) | Max rel. error | Wall (s) | Classical | Effective |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64² | Cold | 5361 | 0.0 | – | 5047 | 0.0 | – | 0 | 10.272 | 1.000 | 1.000 |
| 64² | Prev | 5001 | 6.7 | – | 4867 | 3.6 | – | 4.78e-15 | 8.761 | 1.176 | 1.172 |
| 64² | XL | 5113 | 4.6 | – | 4917 | 2.6 | – | 3.89e-15 | 10.428 | 0.968 | 0.985 |
| 64² | Dual ML | 4809 | 10.3 | 95.1 | 4414 | 12.5 | 100.0 | 3.82e-15 | 10.216 | 1.112 | 1.006 |
| 128² | Cold | 6231 | 0.0 | – | 5660 | 0.0 | – | 0 | 15.329 | 1.000 | 1.000 |
| 128² | Prev | 5840 | 6.3 | – | 5383 | 4.9 | – | 4.08e-15 | 14.830 | 1.036 | 1.034 |
| 128² | XL | 5992 | 3.8 | – | 5402 | 4.6 | – | 3.74e-15 | 13.674 | 1.119 | 1.121 |
| 128² | Dual ML | 5728 | 8.1 | 97.4 | 4862 | 14.1 | 100.0 | 3.95e-15 | 15.720 | 1.044 | 0.975 |

![Paired forward and adjoint PCG counts, gradient discrepancies and timing components at both resolutions](outputs/v060_dual_adjoint_4dvar_speedup.png)

The dotted line marks 10⁻⁸. Exact zeros are omitted on the logarithmic axis. Mean milliseconds per trial follow. Classical speedup counts forward PCG, refinement, adjoint PCG and multigrid setup. The effective ratio includes the whole optimizer step, including all predictor work. The difference between the component sum and total includes the rest of the PDE, loss, backpropagation and optimizer update.

| Grid | Start | Forward | Adjoint | Setup | Predict/history | Train | Guard | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64² | Cold | 107.72 | 76.88 | 5.46 | 0.00 | 0.00 | 0.00 | 256.80 |
| 64² | Prev | 88.69 | 67.39 | 5.52 | 0.86 | 0.00 | 0.00 | 219.02 |
| 64² | XL | 108.73 | 81.93 | 5.60 | 2.41 | 0.00 | 0.00 | 260.70 |
| 64² | Dual ML | 99.38 | 66.22 | 5.25 | 7.34 | 11.25 | 6.04 | 255.40 |
| 128² | Cold | 185.91 | 125.06 | 6.01 | 0.00 | 0.00 | 0.00 | 383.24 |
| 128² | Prev | 177.71 | 122.24 | 5.95 | 0.88 | 0.00 | 0.00 | 370.75 |
| 128² | XL | 161.18 | 116.08 | 6.03 | 2.25 | 0.00 | 0.00 | 341.85 |
| 128² | Dual ML | 168.57 | 129.00 | 6.10 | 6.61 | 9.08 | 7.65 | 393.00 |

[The inverse experiment](benchmarks/v060_dual.py) fits a smooth cylinder’s center, radius, inlet speed and viscosity from both velocity components at 16 probes. It uses matched synthetic observations, three Brinkman IMEX-RK2 steps per trial, upwind transport, harmonic face weights, Δt = 0.16/n and Adam with learning rate 0.08. The loss divides mean squared velocity error by 0.01². The GPU JSON records the exact probe coordinates, parameter scales, initial and target parameter vectors and all evaluated gradients. Each trial has seven projections and seven associated backward solves. All four strategies run an optimizer update at each point on the **same Cold parameter path**. This isolates gradient fidelity and per-trial cost. It does not measure differences in the number of optimization trials to convergence.

[The dual predictor](src/pxd_fluid_world/_insitu_dual.py) keeps an independent online radial basis network for each stage and direction. It fits up to six pairs of normalized residuals and pressure corrections with ridge 10⁻⁴. The first two trials populate history. A later proposal must be finite and have no larger elliptic residual than the previous trial’s impulse. The backward pass differentiates the converged projection with a Sternheimer solve. Warm starts stay outside the derivative graph.

## Run a guarded timestep

Install with `python -m pip install -e ".[dev,figures]"`. The example uses a small CPU grid and prepares one multigrid hierarchy. The predictor only receives the converged solution after each solve.

```python
import torch
import pxd_fluid_world as fw

grid = fw.make_cylinder_domain(32, 16, lx=32, ly=16, cx=8, cy=8, radius=2)
cond = fw.condition_vector(torch.tensor(1., dtype=torch.double), 1., 4/50, grid)
solver = fw.ImplicitPIMPLESolver(grid)
model = fw.InSituVelocityPressurePredictor(grid)
flux = grid.boundary_flux(cond[0])
velocity, impulse = solver.scf.project(flux, flux, plan=solver.plan)
prev, older, dt = (velocity, torch.zeros_like(impulse)), None, 2.

for step in range(10):
    history = fw.BDFHistory(prev[0], older)
    def residual(u, p):
        return solver.evaluate_residuals(u, p, history, dt, cond, grid)

    guess, record = model.predict(prev, residual, bc_flux=flux)
    state, info = solver.solve(guess, history, dt, cond)
    model.observe(state)
    older, prev = prev[0], state
    print(step, record.accepted, info.outer_iters, info.continuity)
```

## Reproduction

All measurements ran sequentially in **hpclogin job 329238** on node17, one NVIDIA L40 (46,068 MiB), eight CPU slots, driver 535.129.03, CUDA 12.1, PyTorch 2.5.1+cu121 and Python 3.10.20 from `$HOME/apps/mlip-gpu-env/bin/python`. The scheduler recorded 53 min 50 s of execution. The benchmark recorded 3,222.70 s, including spin-up and 4D-Var data generation.

The queue permits GPU sharing. An earlier preflight on node24 detected two compute PIDs and exited before benchmarking. The successful allocation requested 45,500 MiB on one GPU. At startup, every ten seconds and at checkpoints, `nvidia-smi` recorded **347 samples, no other compute PIDs and no failed queries**. Brief overlaps between samples cannot be ruled out.

The timing windows exclude common geometry and data preparation, wake development, PDE kernel warm-up, matching of reference inputs, validation and file output. The online predictor starts from scratch inside the timing window. The cluster runs only the [scheduled launcher](benchmarks/run_gpu_v060.sh). Stage the package and benchmark Python files in the v060 run directory, then submit from that directory.

```sh
jsub -q gpu -gpgpu "1 gmem=45500" -n 8 -J pxd_v060 -o gpu.out -e gpu.err bash benchmarks/run_gpu_v060.sh
```

For local development, install the project with its `dev` and `figures` extras. The CPU smoke run writes a separate small report. The renderer uses the synchronized GPU report and produces the three figures at 600 dpi.

```powershell
$py = 'C:/Users/DELL/AppData/Local/Programs/Python/Python312/python.exe'
& $py -m pytest -q
& $py -m ruff check src tests scripts benchmarks
& $py benchmarks/run_v060_gpu_bench.py --fast-cpu
& $py scripts/render_v060_figures.py
```

[The report tests](tests/test_v060_report.py) recompute the velocity probe periods, timings, sustained break-even points, acceptance fractions and gradient errors from the recorded traces.

## Earlier work

[The v0.5 archive](V050_RESULTS.md) includes the earlier solver and tomography demonstrations, model comparisons and reproduction instructions.

[![arXiv](https://img.shields.io/badge/arXiv-2612.24987-b31b1b.svg)](https://arxiv.org/abs/2612.24987)

Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).
