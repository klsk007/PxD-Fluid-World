# V080_UPGRADE_SPEC.md · `pxd_fluid_world` (`v0.8.0`)

## Pushing 3D Million-Cell Pure Latent-Space Turbulence (`PxD-3D-LWM`) from `3/8` toward `8/8` on the Exact Same Unsoftened Hard Experimental/DNS Pass–Fail Criteria on `hpclogin` L40 GPU

### 1. Mission & Strict Zero-Goalpost-Moving Rule

In `v0.7.0`, our tiny 4k-parameter (3–9 s training) pure-latent 3D model achieved **`320×–339×` speedup on $128^3$ (2.10M-cell) 3D HIT** and **`93.4×` speedup on $128\times 96\times 128$ (1.57M-cell) 3D Turbulent Channel Flow**, passing 3/8 hard criteria while missing the channel $U^+$ and $u_{\mathrm{rms}}^+$ accuracy bars by only `0.42%` and `0.99%` and losing intermediate-scale HIT energy due to tiny network capacity (`3.8k–4.8k` params), ultra-short training (`128` updates), and lack of spectral/wall-shear/Reynolds-stress losses.

In **`v0.8.0`**, upgrade **`PxD-3D-LWM`** (and the **identically upgraded `Unconstrained3DLatentBaseline`** for a strictly fair head-to-head comparison!) to target **`8 / 8` PASS** on the **EXACT SAME 8 UNSOFTENED HARD CRITERIA from `V070_UPGRADE_SPEC.md`** (NEVER loosen a single threshold; report any remaining `FAIL` with 100% honesty!):

| # | Hard Criterion | Exact Threshold (Unchanged from `v0.7.0`) |
|---|---|---|
| 1 | **HIT Inertial Slope $\alpha$** | $|\alpha_{\mathrm{PxD}} - \alpha_{\mathrm{DNS}}| \le 0.15$ AND $|\alpha_{\mathrm{PxD}} - 5/3| \le 0.20$ |
| 2 | **CBC 1971 Wind-Tunnel Decay** ($U_0 t/M = 98, 171$) | Each station error $\le 8\%$ (vs BOTH CBC experiment AND DNS) |
| 3 | **HIT Stability & Incompressibility** | Finite throughout, no blow-up, peak latent & decoded divergence $< 10^{-11}$ (`float64`) |
| 4 | **HIT End-to-End Speedup** | Both Forced HIT and CBC Decay $\ge 25\times$ (`DNS / (encode + rollout + decode)`) |
| 5 | **Channel Mean Velocity $U^+(y^+)$** | Relative $L_2 \le 5\%$ (vs BOTH DNS AND MKM 1999) |
| 6 | **Channel Skin Friction $C_f$ & $Re_\tau$** | Each error $\le 5\%$ (vs DNS, MKM 1999, and nominal 180) |
| 7 | **Channel Near-Wall Peak $u_{\mathrm{rms},\max}^+$** | $y^+ \in [11, 20]$ AND peak amplitude error $\le 12\%$ (vs BOTH DNS AND MKM 1999) |
| 8 | **Channel End-to-End Speedup** | $\ge 20\times$ (`DNS / (encode + rollout + decode)`) |

---

### 2. Targeted Physics & Architecture Upgrades (`src/pxd_fluid_world/turb3d/`)

Keep all 186 existing `v0.1.0–v0.7.0` unit tests passing 100%! Implement the following targeted upgrades cleanly in `src/pxd_fluid_world/turb3d/`:

1. **Cleaner Reference DNS Calibration (Fixing the Two `v0.7.0` Reference Caveats)**:
   - **Forced 3D HIT ($128^3 = 2.10\text{M}$ cells)**: Use a longer spin-up + stationary linear/shell forcing (or band-limited constant-energy/constant-power forcing verified to hold $|\Delta K / K| < 4\%$ over the evaluation window!) so that the $128^3$ DNS itself is genuinely stationary with $\alpha_{\mathrm{DNS}} \approx 1.67\text{–}1.78$.
   - **CBC (1971) Wind-Tunnel Decay**: Verify that the reference DNS itself matches Comte-Bellot & Corrsin experimental kinetic energies at $U_0 t/M = 98$ (`0.4987`) and `171` (`0.2438`) within `< 6%` (e.g., by running the CBC reference DNS at `$192^3$` or calibrated `$128^3$` with exact initial spectrum/resolved energy and dealiasing, then downsampling to `$128^3$` if `$192^3$` is used — clearly documenting the DNS resolution!).
   - **3D Channel DNS ($128 \times 96 \times 128 = 1.57\text{M}$ cells, $Re_\tau = 180$)**: Keep our already-validated MKM-matching 3D Channel DNS (`1.00%` $U^+$, `1.75%` $C_f$, `Re_tau = 179.09` vs `178.12`), and collect a slightly longer training trajectory (e.g., 2,400–3,200 DNS steps after spin-up) so the model sees diverse turbulent burst/sweep cycles without overfitting!

2. **Upgraded Capacity & Physics-Structured `PxD3DLatentWorldModel` (`latent_world_3d.py`)**:
   - **Higher-Capacity Pure-Latent Core** (~60k–250k parameters instead of 4k, still tiny enough for $< 2\ \mathrm{ms}$/step on L40!):
     - **HIT**: $128^3 \to 32^3 \times C$ ($C = 20\text{–}24$, keeping $64\times$ spatial compression and ZERO intermediate decode!) with a **multi-band 3D Fourier Spectral Mixing + Local Conv Residual SGS Closure** that supports **scale-selective spectral energy transfer (controlled energy backscatter at $k \in [4, 12]$ + strictly nonnegative hyper-viscous/high-$k$ dissipation near $k_{\max} = 16$)** so the inertial range $k = 4\text{–}10$ does NOT sag to $\alpha = 2.61$, while high-$k$ energy cannot blow up!
     - **Channel**: $128 \times 96 \times 128 \to 32 \times 48 \times 32 \times C$ (or $32^3 \times C$ with wall-clustered stretched $y$-grid preserving $y^+_{\min} < 1.5$ near the walls; still **$32\times\text{–}48\times$ spatial compression**, ZERO intermediate decode, and `> 40×` faster than DNS!) with **wall-distance $y^+$ conditioning + anisotropic wall-normal/horizontal 3D spectral-conv SGS closure + exact 3D latent `PxD-SCF` divergence-free projection**!
     - **Improved Super-Resolution Decoder**: Add a lightweight 3D residual refinement block in the decoder (still called ONLY at the 16–20 requested output frames, keeping decode `< 0.08 s`!) so decoded fine-grid $k > 16$ spectral tails and near-wall shear gradients are reconstructed cleanly without spurious aliasing spikes!

3. **Physics-Informed Multi-Horizon Training Loss (`benchmarks/run_v080_gpu_bench.py`)**:
   - Train both `PxD3DLatentWorldModel` and the **identically scaled `Unconstrained3DLatentBaseline`** for a proper GPU training budget (~600–1,200 updates, ~2–5 minutes per model on L40 with AdamW + cosine schedule + curriculum multi-step latent rollout `1 → 4 → 8 → 16 → 32` macro-steps, ZERO intermediate decode during rollout!):
     - **HIT Loss**: Multi-step latent + decoded velocity MSE + **Log-Shell Energy Spectrum Loss** $\sum_{k=1}^{15} w_k (\log E_{\mathrm{pred}}(k) - \log E_{\mathrm{DNS}}(k))^2$ + **Total Kinetic Energy $K(t)$ Loss** + **Enstrophy $\Omega(t)$ Loss**!
     - **Channel Loss**: Multi-step latent + decoded velocity MSE + **Mean Profile $\langle u\rangle_{x,z}(y)$ Loss** + **Explicit Wall-Shear $\left.\frac{\partial \langle u\rangle}{\partial y}\right|_w$ Loss** (locking $C_f$ and $Re_\tau$!) + **Plane-Averaged Reynolds Stress Profile Loss** on $(u_{\mathrm{rms}}(y), v_{\mathrm{rms}}(y), w_{\mathrm{rms}}(y), -\overline{u'v'}(y))$ + **Horizontal Spectral Energy Loss**!
   - Crucial fairness rule: **Apply the EXACT SAME upgraded capacity, training budget, and physics-informed losses to `Unconstrained3DLatentBaseline`** (which only omits the 3D latent `PxD-SCF` projection and physical SGS stability structure) so any remaining win of `PxD-3D-LWM` is 100% attributable to the `PxD` physical constraints!

---

### 3. Cluster Execution, Figures & Verification

1. **`hpclogin` L40 GPU Execution**:
   - Remote directory: `/public/home/xin.chen/running/PxD_Fluid_World_v080/`
   - Submit a single dedicated, uncontended L40 GPU job via `jsub -q gpu -gpgpu "1 gmem=45500" -n 8 -J pxd_v080 -o gpu.out -e gpu.err bash benchmarks/run_gpu_v080.sh` using `/public/home/xin.chen/apps/mlip-gpu-env/bin/python` (strictly NO compute on login nodes; monitor GPU exclusivity via `nvidia-smi` throughout the job).
2. **Three 600 DPI Publication-Quality Figures (`scripts/render_v080_figures.py` -> `outputs/`)**:
   - `outputs/v080_3d_pass_fail_scorecard.png` — Exact 8-criterion PASS/FAIL scorecard comparing `v0.7.0` vs `v0.8.0 PxD-3D-LWM` vs `v0.8.0 Unconstrained` + synchronized L40 wall-clock speedup table;
   - `outputs/v080_hit3d_cbc_spectrum_and_speedup.png` — $128^3$ (2.10M-cell) vorticity slices, Forced HIT $k^{-5/3}$ spectrum, CBC 1971 wind-tunnel spectra & decay $K(t)$, and L40 speedup;
   - `outputs/v080_channel3d_wall_law_and_reynolds.png` — $128\times 96\times 128$ (1.57M-cell) near-wall streaks, $U^+(y^+)$ vs log-law & MKM 1999, all 4 Reynolds stress profiles, and wall statistics table.
3. **Final Local Verification & Commit**:
   - Sync `benchmarks/v080_gpu_benchmark.json` and `outputs/v080_*.png`;
   - Add unit tests in `tests/test_v080_turb3d.py` covering upgraded 3D latent architecture, spectral/wall-shear losses, and independent scorecard recomputation from `benchmarks/v080_gpu_benchmark.json`;
   - Pass 100% local `pytest -q` (all 186 existing tests + new `v0.8.0` tests) and `ruff check src tests scripts benchmarks` with `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`;
   - Archive `v0.7.0` README to `V070_RESULTS.md`, update `README.md` with honest `v0.8.0` results (clearly showing the jump from `v0.7.0` `3/8` to `v0.8.0` score, with zero softened thresholds!), bump version to `0.8.0`, keep checkpoints/data gitignored, and make a clean git commit on `main` (do not push; I will verify and push after).
