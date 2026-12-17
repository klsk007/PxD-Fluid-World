# PxD-Fluid-World 0.8.0

[L40 measurements](benchmarks/v080_gpu_benchmark.json) · [Upgrade specification](V080_UPGRADE_SPEC.md) · [3D solvers and models](src/pxd_fluid_world/turb3d) · [v0.7 results](V070_RESULTS.md)

**PxD-3D-LWM went from 3/8 to 6/8 on the unchanged hard criteria.** The new passes are the forced-HIT spectral slope, channel mean velocity and near-wall streamwise RMS peak. Two criteria still **FAIL**. CBC energy is too high at station 171, and channel skin friction is 5.0959% below MKM against a 5% limit.

On one NVIDIA L40, end-to-end speedups were **262.83× for forced HIT, 262.77× for CBC decay and 71.11× for channel flow**. The larger network trades some of v0.7's inference speed for better accuracy. The HIT references changed with the DNS calibration. The channel test retained the original held-out trajectory. The version comparison therefore includes changes to both modeling and reference preparation.

## Eight fixed criteria

| Criterion | Hard requirement | v0.7 PxD | v0.8 PxD measurement | v0.8 PxD | v0.8 unconstrained |
| --- | --- | --- | --- | --- | --- |
| HIT slope | Absolute difference ≤ 0.15 vs DNS and ≤ 0.20 vs 5/3 | FAIL | 0.01724 and 0.02342 | **PASS** | FAIL |
| CBC energy | ≤ 8% at both stations vs experiment and DNS | FAIL | Worst 12.35% vs experiment and 16.88% vs DNS | **FAIL** | FAIL |
| HIT stability | Finite, no blow-up, peak divergence < 10⁻¹¹ | PASS | Finite, peak 1.645 × 10⁻¹³ | **PASS** | FAIL |
| HIT speed | Both ≥ 25× | PASS | 262.83× and 262.77× | **PASS** | PASS |
| Channel mean U⁺ | Relative L₂ ≤ 5% vs DNS and MKM | FAIL | 2.03% and 2.91% | **PASS** | FAIL |
| Friction and Reτ | Every error ≤ 5% vs DNS, MKM and nominal Reτ | FAIL | Worst C<sub>f</sub> 5.0959%, worst Reτ 2.17% | **FAIL** | FAIL |
| Streamwise RMS peak | y⁺ ∈ [11, 20] and amplitude error ≤ 12% vs both | FAIL | y⁺ = 14.03, worst amplitude error 1.88% | **PASS** | FAIL |
| Channel speed | ≥ 20× | PASS | 71.11× | **PASS** | PASS |

The [original v0.7 scorer](benchmarks/v070_validation.py) evaluates both arms without changes. The [audit tests](tests/test_v080_turb3d.py) independently derive all eight decisions from the measured fields and timings. The stability check spans every latent state and all requested decodes, flags nonfinite values or a 100-fold increase in maximum absolute latent magnitude, and checks the maximum latent and decoded divergence in float64. It does not enforce monotone energy decay.

![Eight hard criteria across releases and synchronized L40 timings](outputs/v080_3d_pass_fail_scorecard.png)

**Scorecard.** Panel (a) compares the v0.7 and v0.8 PxD models with the v0.8 unconstrained model. Green indicates a pass and red a failure. Panel (b) gives synchronized L40 times for each v0.8 forecast.

## Synchronized L40 wall time

| Case | Model | DNS (s) | Encode (s) | Rollout (s) | Decode (s) | Total (s) | Speedup | Training (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forced HIT | PxD | 38.724176094 | 0.000945874 | 0.103019740 | 0.043367181 | 0.147332795 | 262.8347× | 72.046859 |
| Forced HIT | Baseline | 38.724176094 | 0.000890315 | 0.086346216 | 0.044185743 | 0.131422274 | 294.6546× | 67.175304 |
| CBC decay | PxD | 38.622581560 | 0.000945810 | 0.102544717 | 0.043493483 | 0.146984011 | 262.7672× | 72.003861 |
| CBC decay | Baseline | 38.622581560 | 0.000892036 | 0.085369028 | 0.044273708 | 0.130534772 | 295.8796× | 66.870074 |
| Channel | PxD | 20.768249236 | 0.000818297 | 0.236434698 | 0.054822061 | 0.292075057 | 71.1059× | 123.637470 |
| Channel | Baseline | 20.768249236 | 0.000712056 | 0.202741139 | 0.054754604 | 0.258207798 | 80.4323× | 101.577218 |

**The unconstrained model passed 2/8, both speed criteria.** Its channel timing covers the full loop, including steps after the forecast became unusable. Its peak latent divergence was 90.66 in forced HIT and 46.45 in CBC despite small divergence after the final physical solve.

Each speedup divides DNS time by the synchronized time for one encode, the entire latent rollout and all requested decodes. Both solvers replay warmed CUDA graphs for time stepping on the same device. Preparation, calibration, training, diagnostic replay and storage are excluded. Each entry is one measured forecast without repeat-run uncertainty estimates. The [timing and diagnostic routines](benchmarks/run_v070_gpu_bench.py) are shared with v0.7.

| PxD case | Macro-steps | DNS steps per macro | Decodes | Rollout ms/step | Projection ms | Peak latent divergence | Peak decoded divergence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forced HIT | 128 | 8 | 16 | 0.8048 | 0.083087 | 2.2287e-14 | 1.3223e-13 |
| CBC decay | 129 | 8 | 16 | 0.7949 | 0.083019 | 1.6616e-14 | 1.6450e-13 |
| Channel | 160 | 20 | 20 | 1.4777 | 0.131285 | 3.3550e-13 | 4.0339e-12 |

There were **zero intermediate decodes**. Standalone projection time averages 200 replays. Rollout time already includes every stage projection. All six fits completed 640 updates without a rejected window. The HIT fits finished in 67–72 s, faster than the estimated 2–5 minutes.

UniScheduler job **329771** ran on **node24** for 14 min 38 s with eight CPU slots, Python 3.10.20, PyTorch 2.5.1+cu121 and CUDA 12.1. The benchmark recorded 867.081006 s including calibration and training. At startup, at 10-second intervals and at checkpoints, `nvidia-smi` returned **131 samples with no competing compute PIDs or failed queries**. Sampling cannot exclude brief overlaps.

## Forced isotropic turbulence

The [128³ DNS](src/pxd_fluid_world/turb3d/dns_hit3d.py) advances the rotational Navier–Stokes equations on a periodic 2π cube with exact Fourier projection, 192³ padding for the nonlinear products and integrating-factor RK3. After each free step, the solver supplies the kinetic-energy deficit by scaling only modes with 0 < |k| ≤ 2. The forcing leaves their phases intact and never acts on the fitted shells. The latent models apply this low-band balance to their own resolved energy.

**The first reference run met both calibration targets.** With ν = 0.0041 and K = 1.9, the maximum relative energy change across the 16 forecast outputs was 2.22 × 10⁻¹⁶, compared with a 9.99% rise in v0.7. The fitted exponent was 1.68940 during training and 1.70732 during evaluation. The DNS used 2,048 spin-up steps, 1,024 training steps and 1,024 held-out steps with Δt = 0.004. The evaluation covered 3.63 initial integral turnover times and ended at k<sub>max</sub>η = 1.206.

| Quantity | DNS | PxD | Unconstrained |
| --- | ---: | ---: | ---: |
| Inertial exponent α | 1.707320 | 1.690083 | 0.743402 |
| Mean E(10) | 0.028606 | 0.030342 | 0.018139 |
| Mean energy in shells k ≥ 16 | 0.056521 | 0.054154 | 0.526434 |
| Final K | 1.900000 | 1.886198 | 1.172592 |
| Final enstrophy | 62.613 | 64.737 | 201.185 |
| Final Taylor Reynolds number | 106.92 | 104.39 | 36.81 |

The decoder recovered more of the spectral tail. The root-mean-square difference between log PxD and log DNS shell energies on k = 16–48 fell from 5.785 to 0.198 across the two versions, each with its own DNS. **A cutoff artifact remains.** Mean PxD energy drops to 0.00337 at k = 17 and rebounds to 0.00868 at 18. The inertial-slope test does not cover these shells.

The exponent is the negative least-squares slope of log E(k) versus log k after time averaging on shells 4–10 inclusive. The forcing controls total energy by construction. Agreement on seven shells over a few turnover times gives limited evidence about statistical stationarity and spectral scaling.

## CBC 1971 wind-tunnel decay

The [Comte-Bellot & Corrsin tables](https://courses.washington.edu/mengr544/handouts-12/comtebellot-jfm-71.pdf#page=26) supply all three measured spectra and RMS speeds. The 128³ DNS uses the same 192³ nonlinear padding, physical viscosity and station spacing as v0.7. Length and speed units are 5 cm and 22.2 cm/s, ν = 0.15/(5 × 22.2), and eight steps of 0.0028194 advance one unit of U₀t/M. The measured energies use K = 1.5(u′/22.2)² at full precision.

The new initialization integrates the log-interpolated spectrum in unit shells with a k² continuation below the first measurement. Resolved energy sums to 1.5. Within each shell j, the initial modal energy is weighted by (|k|/j)⁻ᵖ before normalization. The table gives p for the first three shells. Above them p = 2. The preparation evolves phases and restores the initial shell integrals every 32 steps and at the end. **There is no restoration or forcing after station 42.**

| DNS preparation | Population exponent | Conditioning steps | K error at 98 | K error at 171 |
| --- | ---: | ---: | ---: | ---: |
| First trial | 6.000 | 96 | −2.2294% | −9.8434% |
| Selected | 9.086 | 67 | +0.2371% | −3.8740% |

Both reference errors are below 6%, improving on +8.04% and −8.11% in v0.7. The experiment informed the DNS calibration, so those errors describe a calibrated reference. The models train on independent phases (seed 1) and forecast the selected DNS realization (seed 2). This tests phase generalization at one decay condition. The preparatory steps are outside the forecast timing.

| Model | U₀t/M | Experiment K | DNS K | Model K | Error vs experiment | Error vs DNS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PxD | 98 | 0.4986608 | 0.4998432 | 0.4943504 | 0.8644% | 1.0989% |
| PxD | 171 | 0.2437987 | 0.2343539 | 0.2739140 | **12.3525%** | **16.8805%** |
| Unconstrained | 98 | 0.4986608 | 0.4998432 | 0.6699288 | 34.3456% | 34.0278% |
| Unconstrained | 171 | 0.2437987 | 0.2343539 | 0.4103038 | 68.2962% | 75.0787% |

**PxD fails the decay test.** At 171 it retains 0.24538 in shells below 16 against 0.20130 in DNS. The tail above that split is slightly deficient (0.02853 vs 0.03306). At 98, excess low-shell energy and missing tail energy largely cancel in K. The first decoded output at U₀t/M = 50 overshoots to **3.39750**, compared with 1.26522 in DNS and 1.5 initially. This is a substantial nonphysical transient despite passing the fixed numerical stability test. The fine-grid DNS itself remains limited at high k, with k<sub>max</sub>η increasing from 0.430 to 0.821.

![Forced HIT vorticity, spectra and energy, CBC spectra and decay, and L40 speedup](outputs/v080_hit3d_cbc_spectrum_and_speedup.png)

**Isotropic turbulence.** Panels (a–c) show forced ω<sub>z</sub> in x–y at z = π and macro-step 128 for DNS, PxD and the unconstrained model, with shared blue-to-red limits at the DNS 99.5th percentile of absolute vorticity. Panel (d) shows mean shell energy with the fitted range shaded and a dotted k⁻⁵ᐟ³ guide. Panel (e) shows K/K₀ with a ±4% band. Panels (f–g) compare CBC spectra at 98 and 171, (h) shows decay and (i) shows forecast speedups. Dark solid, blue dashed and orange dash-dot curves denote DNS, PxD and unconstrained predictions. Hollow circles show the initial measured spectrum and green dots show CBC measurements at the indicated stations.

## Channel flow at nominal Reτ = 180

**The mean profile and the near-wall peak now pass. Friction still fails.** PxD's C<sub>f</sub> is 3.4100% below DNS and 5.0959% below MKM. The latter misses the 5% limit by 0.0959 percentage points. Reτ passes all three of its comparisons. The 0.292075 s forecast includes 20 decodes over 160 uninterrupted latent steps, spanning 2.40 streamwise box transits.

The [channel DNS](src/pxd_fluid_world/turb3d/dns_channel3d.py) uses the same seed (17), 2π × 2 × π box, ν = 1/180, constant pressure force and Δt = 0.0003 as v0.7. Horizontal products use the 2/3 rule. The staggered wall-normal grid has its first cell at nominal y⁺ = 0.505, compared with 1.042 on the latent grid. The pressure projection uses horizontal FFTs and a diagonalized tridiagonal wall-normal operator.

Training now uses steps 5,600–8,000, up from 1,600 to 2,400 DNS steps. Before training, the extended window gave 2.754% U⁺ error against [Moser, Kim & Mansour (1999)](https://turbulence.oden.utexas.edu/MKM_1999.html), Reτ = 176.15 and a peak of 2.699 at y⁺ = 14.04. The original held-out interval from 8,000 to 11,200 reproduced the v0.7 DNS, with U⁺ error 1.001% and friction error 1.745% relative to the [MKM profiles](https://torroja.dmt.upm.es/turbdata/agard/chapter5/PCH10/chan180/profiles/).

| Source | Reτ | C<sub>f</sub> | Bulk speed | Peak y⁺ | Max u⁺ RMS | Max v⁺ RMS | Max w⁺ RMS | Max −⟨u′v′⟩⁺ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MKM | 178.1200 | 0.00813601 | 15.6787 | 15.2810 | 2.6581 | 0.8362 | 1.0873 | 0.7231 |
| DNS | 179.0932 | 0.00799400 | 15.7376 | 14.2726 | 2.7235 | 0.8710 | 1.1400 | 0.7740 |
| PxD | 176.0987 | 0.00772141 | 15.7453 | 14.0339 | 2.6722 | 0.8624 | 1.1040 | 0.7372 |
| Unconstrained | — | — | — | — | — | — | — | — |

| PxD relative error | U⁺ | C<sub>f</sub> | Reτ | Peak amplitude |
| --- | ---: | ---: | ---: | ---: |
| vs DNS | 2.0276% | 3.4100% | 1.6720% | 1.8845% |
| vs MKM | 2.9091% | **5.0959%** | 1.1348% | 0.5306% |
| vs nominal 180 | — | — | 2.1674% | — |

The unconstrained run exceeded the blow-up limit at step 71 and became nonfinite at step 74. Its latent divergence had already reached 94.24 by the first output. All three channel accuracy tests fail for this arm.

Statistics pool both walls, time and horizontal planes. A quadratic one-sided gradient determines wall shear. U⁺ errors use linear interpolation on each reference's y⁺ grid with zero at the wall and constant continuation beyond the last cell center. These are short-time averages in a finite periodic box.

![Channel streaks, wall law, Reynolds stresses and friction](outputs/v080_channel3d_wall_law_and_reynolds.png)

**Channel comparison.** Panels (a–c) show streamwise fluctuations at the first common output (step 8) in x–z at nominal y⁺ ≈ 14.35 for DNS, PxD and the unconstrained model. Blue and red denote negative and positive fluctuations, with shared limits at the DNS 99.5th percentile of absolute magnitude. Panel (d) compares mean velocity with the viscous and log laws. Panels (e–g) show streamwise, wall-normal and spanwise RMS, (h) shows Reynolds shear and (i) reports wall statistics. The shaded band marks the allowed peak location. Dark solid and blue dashed curves denote DNS and PxD. The orange key identifies the failed unconstrained run. Green circles show every second MKM point.

## What changed in v0.8.0

[PxD-3D-LWM](src/pxd_fluid_world/turb3d/latent_world_3d.py) stores three coarse velocity components and 21 learned subgrid channels. The initial velocity comes from Fourier restriction, with staggered four-point interpolation in the channel. A strided 3D convolution encodes the residual state. The latent state, FFTs, pressure solves and diagnostics use float64. The convolutional networks use float32.

| Case | Fine grid | Latent grid × channels | Spatial compression | Scalar compression | Parameters per arm |
| --- | --- | --- | ---: | ---: | ---: |
| Forced HIT and CBC | 128³ | 32³ × 24 | 64× | 8× | 103,231 |
| Channel | 128 × 96 × 128 | 32 × 48 × 32 × 24 | 32× | 4× | 83,583 |

The [subgrid model](src/pxd_fluid_world/turb3d/sgs.py) combines three Fourier bands, a local residual convolution and evolving memory. Its statistical coefficients are estimated once from the training segment. Neither rollout reads a future DNS frame, an experimental table or a station index.

- **HIT** uses rotational advection with integrating-factor RK3 and a spherical latent cutoff. Bounded transfer on shells 4–12 can return energy to resolved scales. The constrained high-wavenumber sink is nonnegative. Steady forcing uses training-average shell fractions. Free decay fits log shell fractions and log energy loss rate against log resolved kinetic energy. These are empirical closures for this flow family.
- **Channel** uses a translating frame and SSPRK3 with pressure projection at each stage. Separate horizontal and wall-normal kernels use wall distance, local mean speed and measured shear. Two eddy viscosities control horizontal damping and wall-damped vertical fluxes. A relaxation term uses coarse training averages of mean velocity and fluctuation variances. The near-wall prior accounts for the imposed pressure gradient. The mean correction integrates to zero across the channel. The measured friction velocity comes from the decoded wall derivative.
- **Outputs** combine spectral prolongation with 3D residual refinement on the compressed grid, learned subcell upsampling, filtering and a fine-grid pressure projection. Each rollout encodes once and saves only requested latent snapshots. The decoder never feeds back into the dynamics.

### Matched optimization and ablation

Both arms use identical initial trainable tensors, training data, horizon schedule, loss weights, decoder and final physical projection. The unconstrained arm omits the latent pressure solve and replaces positive SGS gains with signed gains matched in value and derivative at zero. The comparison measures the joint effect of these changes. It does not separate them.

Each fit takes 640 AdamW updates, 128 at each horizon of 1, 4, 8, 16 and 32 macro-steps. The learning rate decays from 0.001 to 0.00005 on a cosine schedule. A training window has one terminal decode. The archive records initial-weight hashes, loss traces and rejected windows.

| [Loss terms](src/pxd_fluid_world/turb3d/losses.py) | HIT weight | Channel weight |
| --- | ---: | ---: |
| Latent velocity / decoded velocity | 0.15 / 0.12 | 0.15 / 0.10 |
| Log shell energy k = 1–15 / spectral tail | 1 / 0.04 | — |
| Total K / resolved K / enstrophy | 16 / 3 / 0.4 | — |
| Mean profile / shear at both walls | — | 8 / 4 |
| Three plane RMS profiles and −⟨u′v′⟩ / horizontal spectrum | — | 2 / 0.3 |

The log-spectrum term doubles the weight of shells 4–10. The tail term covers shells 16–48 with a floor proportional to target energy. The channel spectrum retains distinct horizontal wavenumbers and integrates with cell-volume weights.

## Reproduction

Use the `.v080()` constructor for the 24-channel architecture. The original 12-channel constructor remains available for v0.7. The following example runs from the cluster project directory on an allocated GPU with the saved forced-HIT checkpoint. The state dictionary includes the fitted subgrid statistics. Supply a float64 initial field with shape (3, 128, 128, 128).

```python
import torch
from pxd_fluid_world.turb3d import PxD3DLatentWorldModel

model = PxD3DLatentWorldModel.v080(
    "hit", nu=0.0041, forcing=1.9, dtype=torch.float64, device="cuda"
)
model.load_state_dict(torch.load("checkpoints/forced_pxd.pt", weights_only=True))
model.eval()

@torch.no_grad()
def forecast(initial):
    state = model.encode(initial.to(device="cuda", dtype=torch.float64)[None])
    final = model.rollout_latent(state, dt=0.032, steps=128)
    return model.decode(final)[0]
```

Run the [benchmark](benchmarks/run_v080_gpu_bench.py) through the scheduler on one unoccupied NVIDIA L40. The [launcher](benchmarks/run_gpu_v080.sh) selects `/public/home/xin.chen/apps/mlip-gpu-env/bin/python` and rejects login hosts. The following commands assume an empty run directory for a new measurement. Preserve the archive before running again.

```sh
tar -czf v080_code.tar.gz --exclude=__pycache__ src/pxd_fluid_world benchmarks/run_v030_gpu_bench.py benchmarks/run_v070_gpu_bench.py benchmarks/v070_validation.py benchmarks/run_v080_gpu_bench.py benchmarks/run_gpu_v080.sh
scp v080_code.tar.gz hpclogin:/public/home/xin.chen/running/PxD_Fluid_World_v080/
ssh hpclogin
source /etc/profile
cd /public/home/xin.chen/running/PxD_Fluid_World_v080
tar -xzf v080_code.tar.gz
jsub -q gpu -gpgpu "1 gmem=45500" -n 8 -J pxd_v080 -o gpu.out -e gpu.err bash benchmarks/run_gpu_v080.sh
```

The JSON contains the processed data for all panels. The six model state dictionaries remain in the run directory under `checkpoints/{forced,cbc,channel}_{pxd,baseline}.pt`. To render and verify the checked-in measurements locally with the `dev` and `figures` extras installed, run

```powershell
$py = 'C:/Users/DELL/AppData/Local/Programs/Python/Python312/python.exe'
& $py scripts/render_v080_figures.py
& $py -m pytest -q
& $py -m ruff check src tests scripts benchmarks
```

## Earlier work

[v0.7 3D turbulence](V070_RESULTS.md) · [v0.6 implicit PIMPLE and online prediction](V060_RESULTS.md) · [v0.5 pressure projection and tomography](V050_RESULTS.md) · [v0.4](V040_RESULTS.md) · [v0.3](V030_RESULTS.md) · [v0.2](V020_RESULTS.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.24987-b31b1b.svg)](https://arxiv.org/abs/2612.24987)

Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).
