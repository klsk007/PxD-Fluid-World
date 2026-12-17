# PxD-Fluid-World 0.7.0

[L40 measurements](benchmarks/v070_gpu_benchmark.json) · [Validation protocol](V070_UPGRADE_SPEC.md) · [3D source](src/pxd_fluid_world/turb3d) · [v0.6 archive](V060_RESULTS.md)

**PxD-3D-LWM passed 3 of 8 criteria on one NVIDIA L40.** The 32³ latent forecasts were 320.44× faster than the forced 128³ solver, 339.10× faster for wind-tunnel decay and 93.41× faster for the 128 × 96 × 128 channel. The model kept the HIT flow divergence-free through the full rollouts. **All five accuracy criteria failed.** It lost energy at intermediate scales, predicted too much decay and underestimated wall shear and turbulent stresses.

The unconstrained model ran faster in all three cases and passed 2 of 8 criteria. Its latent divergence grew to 41.19 in forced HIT, 32.06 in decay and 139.94 in the channel. The final pressure projection made its output divergence small while leaving those errors in the evolving state.

## Hard validation results

| Test | Required | PxD measurement | PxD | Unconstrained |
| --- | --- | --- | --- | --- |
| HIT slope | Absolute difference ≤ 0.15 from DNS and ≤ 0.20 from 5/3 | 0.79644 and 0.94086 | **FAIL** | FAIL |
| CBC energy at 98 and 171 | Each error ≤ 8% | Up to 17.54% vs experiment and 22.66% vs DNS | **FAIL** | FAIL |
| HIT stability | Finite throughout, peak divergence < 10⁻¹¹ | Finite, 1.491 × 10⁻¹³ | **PASS** | FAIL |
| HIT speed | ≥ 25× | 320.44× forced and 339.10× decay | **PASS** | PASS |
| Channel mean velocity | Relative L₂ ≤ 5% | 5.42% vs DNS and 6.26% vs MKM | **FAIL** | FAIL |
| Skin friction and Reτ | Each error ≤ 5% | Max 10.26% in friction and 4.79% in Reτ | **FAIL** | FAIL |
| Streamwise RMS peak | y⁺ from 11 to 20 and amplitude error ≤ 12% | y⁺ = 15.45, amplitude error up to 15.08% | **FAIL** | FAIL |
| Channel speed | ≥ 20× | 93.41× | **PASS** | PASS |

[Scoring code](benchmarks/v070_validation.py) requires agreement with both references wherever two are named. Reτ is also checked against the nominal 180. The speed test covers both HIT runs. Divergence takes the maximum over every latent step, including the initial state, and all decoded outputs. The stability check flags any nonfinite field or a 100-fold increase in the maximum absolute latent value. The [report tests](tests/test_v070_report.py) independently recompute the eight decisions for each model.

![Pass and fail decisions with the measured L40 time breakdown](outputs/v070_3d_pass_fail_scorecard.png)

## L40 wall time

| Case | Model | DNS (s) | Encode (s) | Rollout (s) | Decode (s) | Total (s) | Speedup | Training (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forced HIT | PxD | 40.287646711 | 0.000928715 | 0.086569253 | 0.038227666 | 0.125725634 | 320.4410× | 3.078147 |
| Forced HIT | Baseline | 40.287646711 | 0.000877094 | 0.069755230 | 0.038141344 | 0.108773667 | 370.3805× | 2.716226 |
| CBC decay | PxD | 38.651256692 | 0.000912145 | 0.074013844 | 0.039055765 | 0.113981754 | 339.1004× | 2.824428 |
| CBC decay | Baseline | 38.651256692 | 0.000859007 | 0.057141956 | 0.039027520 | 0.097028483 | 398.3496× | 2.296808 |
| Channel | PxD | 20.764187675 | 0.000751205 | 0.172446143 | 0.049089707 | 0.222287055 | 93.4116× | 8.868961 |
| Channel | Baseline | 20.764187675 | 0.000650626 | 0.138988014 | 0.049198221 | 0.188836861 | 109.9583× | 5.836940 |

The [driver](benchmarks/run_v070_gpu_bench.py) measures a single warmed forecast with synchronized wall clocks. DNS and latent solvers each replay a CUDA graph for one time step. DNS produces physical fields at the same output times. Each network encodes once, advances continuously, saves only requested latent frames and decodes all of them. Speedup divides DNS seconds by the sum of encode, rollout and decode seconds. It excludes spin-up, training, graph preparation, diagnostic replay and file I/O. These are inference timings without repeat-run uncertainty estimates. HIT has 4,820 trainable parameters per model and the channel has 3,812.

| Run | Macro-steps | DNS steps per macro-step | Outputs | PxD peak latent divergence | PxD peak output divergence | Latent projection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forced HIT | 128 | 8 | 16 | 2.35 × 10⁻¹⁴ | 1.49 × 10⁻¹³ | 0.080525 ms |
| CBC decay | 129 | 8 | 16 | 1.59 × 10⁻¹⁴ | 9.36 × 10⁻¹⁴ | 0.080662 ms |
| Channel | 160 | 20 | 20 | 1.39 × 10⁻¹³ | 1.61 × 10⁻¹² | 0.108720 ms |

The standalone projection met the < 0.5 ms design target in each case, measured over 200 replays. The rollout column already includes all stage projections. There were **zero intermediate decodes**. A separate replay checked every latent state outside the timing window. These results apply to float64 states. Exploratory CPU checks of channel projection in float32 exceeded the 10⁻⁵ tolerance.

Job **329648** ran on **node24** with eight CPU slots, PyTorch 2.5.1+cu121, CUDA 12.1 and Python 3.10.20. UniScheduler recorded 5 min 22 s of execution. The benchmark measured 299.942164 s including spin-up, training, forecasts and checks. At startup, at 10-second intervals and at checkpoints, `nvidia-smi` returned **41 samples, zero other compute PIDs and zero failed queries**. Sampling cannot exclude brief overlaps between checks.

## Forced isotropic turbulence

The model lost energy at intermediate wavenumbers. At shell 10 the mean E(k) fell from 0.02681 in DNS to 0.01444 in PxD. The unconstrained run had a slightly closer exponent, but its final kinetic energy was only 10.9% of DNS.

| Quantity | DNS | PxD | Unconstrained |
| --- | ---: | ---: | ---: |
| Exponent α | 1.81108 | 2.60753 | 2.46146 |
| Final K | 2.134967 | 2.225650 | 0.232682 |
| Final enstrophy | 56.508 | 28.177 | 4.880 |
| Final dissipation | 0.56508 | 0.28177 | 0.04880 |
| Final Taylor Reynolds number | 103.71 | 153.10 | 38.46 |

The [HIT solver](src/pxd_fluid_world/turb3d/dns_hit3d.py) advances the rotational Navier–Stokes equations on a periodic 2π cube. It pads all three dimensions to 192³ for nonlinear products, projects spectrally with the Leray operator and uses integrating-factor RK3 for viscosity. The forced run injects 0.6 units of power per unit mass into 0 < |k| ≤ 2 at ν = 0.005. Spin-up lasts 1,280 steps from a low-wavenumber Gaussian spectrum. Training uses the next 512 steps and the held-out forecast spans 1,024 steps. The DNS step is 0.004 and the latent step is 0.032. The exponent is the negative least-squares slope of log shell energy against log wavenumber on shells 4–10, after averaging 16 output spectra.

The forecast spans 4.096 time units, or 3.30 initial integral turnover times. DNS ended with k<sub>max</sub>η = 1.366. **Stationarity remains uncertain.** Despite constant power input, DNS energy rose 9.99% from 1.941045 to 2.134967 during the forecast. Seven shells support a limited comparison with 5/3. They do not establish an extended stationary inertial range.

## Wind-tunnel decay

| Station U₀t/M | Experiment K | DNS K | PxD K | Unconstrained K | PxD error vs experiment | PxD error vs DNS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 1.500000 | 1.500000 | Initial input | Initial input | — | — |
| 98 | 0.498661 | 0.538773 | 0.416689 | 0.053299 | 16.44% | 22.66% |
| 171 | 0.243799 | 0.224020 | 0.201048 | 0.017366 | 17.54% | 10.25% |

**The numerical reference itself missed the 8% experimental tolerance.** It was 8.044% high at 98 and 8.113% low at 171. The grid under-resolves the high-wavenumber tail. Its measured k<sub>max</sub>η rose from 0.430 to 0.793. Both experimental and simulated energies remain visible because the two comparisons answer different questions.

The [Comte-Bellot & Corrsin wind-tunnel tables](https://courses.washington.edu/mengr544/handouts-12/comtebellot-jfm-71.pdf#page=26) supply the three measured spectra and single-component RMS speeds. Length and speed scales are 5 cm and 22.2 cm/s. K = 1.5(u′/22.2)² uses the measured RMS speeds in cm/s. We interpolate the initial spectrum in log space, normalize its resolved energy to K = 1.5, and use independent random phases for training and testing (seeds 1 and 2). Both cover the same decay interval. This tests new phases at one experimental condition. One macro-step advances one unit of U₀t/M, with eight DNS steps per unit, M = 5.08 cm and U₀ = 1,000 cm/s. The dimensionless viscosity is 0.00135135 and the DNS time step is 0.0028194. The decoder produces little spectral energy above the latent cutoff and shows spurious high-wavenumber peaks.

![Forced vorticity, spectral comparison, experimental energy decay and L40 timings](outputs/v070_hit3d_cbc_spectrum_and_speedup.png)

## Channel flow at nominal Reτ = 180

PxD underestimated turbulent fluctuations and wall shear. Its streamwise RMS peak was in the required location but 15.08% too low against DNS and 12.99% too low against MKM. The baseline retained far less shear stress. Its peak latent divergence reached 139.94, even though the final fine-grid pressure solve reduced output divergence to 1.09 × 10⁻¹¹.

| Source | Reτ | C<sub>f</sub> | Bulk speed | Peak y⁺ | Max u⁺ RMS | Max v⁺ RMS | Max w⁺ RMS | Max −⟨u′v′⟩⁺ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MKM | 178.12 | 0.008136 | 15.679 | 15.28 | 2.658 | 0.836 | 1.087 | 0.723 |
| DNS | 179.09 | 0.007994 | 15.738 | 14.27 | 2.724 | 0.871 | 1.140 | 0.774 |
| PxD | 171.38 | 0.007301 | 15.758 | 15.45 | 2.313 | 0.673 | 0.970 | 0.534 |
| Unconstrained | 153.14 | 0.005789 | 15.813 | 6.65 | 1.998 | 0.385 | 0.457 | 0.066 |

| Relative error | U⁺ vs DNS / MKM | C<sub>f</sub> vs DNS / MKM | Reτ vs DNS / MKM | Reτ vs 180 | Peak height vs DNS / MKM |
| --- | ---: | ---: | ---: | ---: | ---: |
| PxD | 5.42% / 6.26% | 8.66% / 10.26% | 4.31% / 3.78% | 4.79% | 15.08% / 12.99% |
| Unconstrained | 21.56% / 22.23% | 27.58% / 28.84% | 14.49% / 14.02% | 14.92% | 26.65% / 24.85% |

![Near-wall streaks, mean velocity, wall laws and Reynolds stresses](outputs/v070_channel3d_wall_law_and_reynolds.png)

The [channel solver](src/pxd_fluid_world/turb3d/dns_channel3d.py) uses a 2π × 2 × π box, half-height δ = 1, ν = 1/180 and a constant unit pressure force. Horizontal Fourier products use the 2/3 rule. A staggered finite-volume grid resolves the first cell center at nominal y⁺ ≈ 0.505. The tridiagonal Neumann pressure operator is diagonalized once in the cell-volume norm and inverted independently for each horizontal Fourier mode. The walls impose no slip. Wall-normal diffusion uses Crank–Nicolson and explicit terms use Adams–Bashforth.

The seed uses correlated random perturbations with [Moser, Kim & Mansour (1999) profile amplitudes](https://turbulence.oden.utexas.edu/MKM_1999.html). The solver evolves freely after initialization. The [archived reference](https://torroja.dmt.upm.es/turbdata/agard/chapter5/PCH10/chan180/profiles/) has measured Reτ = 178.12. After 6,400 spin-up steps, the first 1,600-step training window passed the turbulence checks before any fitting. Its mean-velocity error was **2.926%**, measured Reτ **175.93**, and peak streamwise RMS **2.659 at y⁺ = 14.02**. Maxima of vᵣₘₛ⁺, wᵣₘₛ⁺ and −⟨u′v′⟩⁺ were 0.845, 1.101 and 0.734. The pressure gradient sets a target. A one-sided wall derivative gives the measured friction velocity.

The forecast begins at step 8,000 and covers 3,200 more DNS steps of 0.0003. Each of the 160 latent steps advances 0.006. The horizon spans **2.40 streamwise box transits** at the DNS bulk speed, or 0.96 nominal friction time units. Statistics pool 20 outputs over x, z and time and fold the walls with odd symmetry for shear. The mean profile uses relative L₂ on each reference's y⁺ positions, with zero velocity at the wall and a constant continuation above the last cell center. Held-out DNS agreed with MKM to 1.00% in U⁺, 1.75% in skin friction and 2.46% in peak amplitude. This is a short statistical sample in a finite box.

## How the model works

[PxD-3D-LWM](src/pxd_fluid_world/turb3d/latent_world_3d.py) encodes a velocity volume once. Three channels carry the coarse velocity, and a strided 3D convolution learns nine channels of subgrid information. All time steps use the same 12 × 32³ state. Requested states are saved on that grid and decoded after the rollout. No intermediate volume is decoded and fed back. Each output includes spectral prolongation, a learned residual and a fine-grid pressure projection.

| Grid | Input sites | Latent sites | Fewer sites | Fewer scalars (3 → 12 channels) |
| --- | ---: | ---: | ---: | ---: |
| HIT, 128³ | 2,097,152 | 32,768 | 64× | 16× |
| Channel, 128 × 96 × 128 | 1,572,864 | 32,768 | 48× | 12× |

A radial Fourier multiplier and local residual network condition the stress model on viscosity. Two nonnegative coefficients control dissipation. HIT uses scale-dependent eddy viscosity with rotational advection and integrating-factor RK3. The channel uses wall-damped fluxes, a moving frame with Fourier translation and projected SSPRK3. The SGS contribution to the energy balance is nonpositive. The discrete rollout still requires a stability check.

Both models use the same initial weights, parameter count, data windows and output projection. The baseline removes the latent pressure solve and allows signed SGS coefficients. The comparison tests these two changes together. The state and pressure solves use float64 and learned layers use float32. For each case, both models train with AdamW at 0.002 over windows of 1, 2, 4 and 8 steps, 32 updates per horizon. All 128 updates completed in each of the six fits. The loss combines normalized field error, energy or plane RMS error and coarse velocity error.

```python
import torch
from pxd_fluid_world.turb3d import HIT3D, PxD3DLatentWorldModel

# Small CPU example with untrained weights
dns = HIT3D(16)
model = PxD3DLatentWorldModel("hit", (16,) * 3, (4,) * 3,
                              forcing=dns.forcing, dtype=torch.float64)
with torch.no_grad():
    z = model.encode(dns.initialize()[None])
    z = model.rollout_latent(z, dt=0.032, steps=128)
    prediction = model.decode(z)
```

## Reproduction

The [benchmark](benchmarks/run_v070_gpu_bench.py) runs all three trajectories sequentially. From the repository root, stage the following files and submit from the specified run directory on hpclogin. The queue allows GPU sharing. The memory request reserves 45,500 MiB on one L40, and the launcher checks the device and compute PIDs. The cluster Python executable is `/public/home/xin.chen/apps/mlip-gpu-env/bin/python`. Keep training and solvers on allocated compute nodes.

```sh
tar -czf v070_code.tar.gz --exclude=__pycache__ src/pxd_fluid_world benchmarks/run_v030_gpu_bench.py benchmarks/v070_validation.py benchmarks/run_v070_gpu_bench.py benchmarks/run_gpu_v070.sh
scp v070_code.tar.gz hpclogin:/public/home/xin.chen/running/PxD_Fluid_World_v070/
ssh hpclogin
source /etc/profile
cd /public/home/xin.chen/running/PxD_Fluid_World_v070
tar -xzf v070_code.tar.gz
jsub -q gpu -gpgpu "1 gmem=45500" -n 8 -J pxd_v070 -o gpu.out -e gpu.err bash benchmarks/run_gpu_v070.sh
```

The archived JSON includes the training traces, spectra, wall profiles, slices and GPU checks. The [renderer](scripts/render_v070_figures.py) needs only this file. Full fields and weights stay out of Git. The run saved six model state dictionaries under `checkpoints/` on the cluster. The checked-in measurements can be verified locally with the `dev` and `figures` extras installed.

```powershell
$py = 'C:/Users/DELL/AppData/Local/Programs/Python/Python312/python.exe'
& $py -m pytest -q
& $py -m ruff check src tests scripts benchmarks
& $py scripts/render_v070_figures.py
```

## Earlier work

[v0.6 implicit PIMPLE and online prediction](V060_RESULTS.md) · [v0.5 pressure projection and tomography](V050_RESULTS.md) · [v0.4](V040_RESULTS.md) · [v0.3](V030_RESULTS.md) · [v0.2](V020_RESULTS.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.24987-b31b1b.svg)](https://arxiv.org/abs/2612.24987)

Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).
