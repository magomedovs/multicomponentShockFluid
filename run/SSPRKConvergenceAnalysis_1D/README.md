# SSP-RK convergence analysis

This report summarizes the timestep and mesh convergence studies for the [periodic-wave benchmark](../SSPRKTemporalConvergence_1D/README.md), the legacy solver diagnostics, and the stock `shockFluid` comparison.

With OpenFOAM 14 loaded and the solver built, run `python3 plot.py` or `python3 plot.py --cfl 0.2` inside the benchmark case to regenerate the figures, CSV tables, and any solver failure logs. The default CFL 0.5 run writes to `plots`. The CFL 0.2 run writes to `plots/CFL_0.2`. Run `python3 run/SSPRKCrankNicolson_1D/checkCrankNicolson.py` from the repository root to regenerate `CrankNicolson/verification.json`.

OpenFOAM 14 verification measured finest-pair temporal orders of 1.071, 2.000, 3.000, and 3.000 for `legacy`, `SSPRK2`, `SSPRK3`, and `SSPRK43`, respectively. At advective CFL 0.5, the finest-pair mesh orders were 0.932 for legacy/upwind, 0.868 for SSPRK2/upwind, and 1.717 for SSPRK2/vanLeer. Legacy/vanLeer produced a negative temperature before ten crossings on every tested mesh, so no final-time errors or convergence orders are reported for that combination. The limited van Leer mesh study has not reached a measured order of two at 1,024 cells.

The larger mesh-study error for SSPRK2/upwind comes from numerical diffusion. Legacy Euler's time error partly cancels the diffusion introduced by upwind reconstruction. SSPRK2 integrates the same diffusive spatial operator more accurately, retaining more of its damping. Although the legacy density equation uses `fvm::ddt`, its advective flux is explicit, so this test advances density with forward Euler.

For this constant-velocity wave, a modified-equation expansion gives the leading effective numerical diffusivities at fixed advective CFL:

$$
C = \frac{u\Delta t}{\Delta x}, \qquad
\nu_{\mathrm{legacy}} = \frac{u\Delta x}{2}(1-C), \qquad
\nu_{\mathrm{SSPRK2}} = \frac{u\Delta x}{2}
\quad\text{(leading order)}.
$$

At CFL 0.5, legacy therefore has approximately half the leading numerical diffusion. After ten crossings on 1,024 cells, the generated `plots/mesh_convergence.csv` reports these measurements.

| Method | Retained density-wave amplitude | Normalized density RMS error |
| --- | ---: | ---: |
| Analytical advection | 1.000000 | 0 |
| Legacy + upwind | 0.908116 | 0.006497 |
| SSPRK2 + upwind | 0.824675 | 0.012397 |
| Exact time integration of the upwind spatial operator | 0.824676 | 0.012397 |

The last row is a calculated reference for the spatially discrete equations. The analytical and numerical Fourier amplification factors independently explain these results. With $N$ cells, $\theta=2\pi/N$, and $z=-C(1-e^{-i\theta})$, the per-step factors are

$$
G_{\mathrm{legacy}}=1+z, \qquad
G_{\mathrm{SSPRK2}}=1+z+\frac{z^2}{2}, \qquad
G_{\mathrm{exact\ time}}=e^z.
$$

After $M$ steps, the retained amplitude is $|G^M|$. For this normalized density wave of initial amplitude 0.1 and an integer number of crossings, its RMS error against analytical advection is $0.1|G^M-1|/\sqrt{2}$. Using $N=1024$, $C=0.5$, and $M=20480$ reproduces both measured upwind errors to roundoff. At this CFL, legacy also transports the Fourier mode without phase error, while damping its amplitude.

The mesh study measures combined spatial and temporal error, so cancellation can make legacy look better. The separate timestep study compares against the exact-in-time upwind spatial discretization and isolates time integration error: SSPRK2 converges at second order, while legacy tends toward first order. Higher temporal order alone cannot remove upwind's first-order spatial diffusion.

At CFL 0.2, all 16 timestep-refinement runs completed ten crossings. Their finest-pair temporal orders and density errors against the discrete reference were:

| Integrator | Finest density RMS error | Temporal order |
| --- | ---: | ---: |
| Legacy | 5.946359e-4 | 1.028070 |
| SSPRK2 | 2.385668e-7 | 2.000030 |
| SSPRK3 | 7.317045e-11 | 3.000285 |
| SSPRK43 | 3.656647e-11 | 3.001013 |

All 28 CFL 0.2 mesh runs completed ten crossings. Their density errors against continuous advection and finest-pair mesh orders were:

| Integrator / reconstruction | Density RMS error, 1,024 cells | Mesh order |
| --- | ---: | ---: |
| Legacy / upwind | 1.010528e-2 | 0.893046 |
| Legacy / vanLeer | 7.742909e-1 | -0.340238 |
| SSPRK2 / upwind | 1.239733e-2 | 0.867639 |
| SSPRK2 / vanLeer | 5.250777e-5 | 1.726400 |

The CFL 0.2 run writes its figures and CSV tables to `plots/CFL_0.2`. `profiles.png` shows the full numerical excursions, while `profiles_zoom.png` shows the analytical ranges with padding; all series remain included in both views. `convergence.png` compares timestep and mesh refinement. SSPRK2/vanLeer has a smaller error at CFL 0.2 than at CFL 0.5, but its measured mesh order remains below two through 1,024 cells.

Legacy/vanLeer at CFL 0.2 completed all seven meshes without a negative-temperature abort, but its errors increased with refinement. On 1,024 cells, normalized density ranged from 0.1575 to 3.7937 instead of the analytical 0.9 to 1.1, with strong spurious higher Fourier modes. Completion and conservation checks therefore do not establish convergence or accuracy for this configuration. Reducing CFL from 0.5 to 0.2 avoided the observed abort but did not make legacy/vanLeer reliable for this benchmark.

Both `Allrun` and `Allrun-parallel` were also verified in temporary copies at CFL 0.2, with `deltaT 3.125e-6` on 128 cells. The serial and two-rank runs each completed 6,400 SSPRK2 steps, wrote all ten crossing times, and produced the final line sample. Reconstructed final fields agreed to roundoff: maximum absolute differences were approximately 1.1e-14 for density, 3.1e-12 m/s for velocity, and 1.3e-9 Pa for pressure.

The legacy implementation was compared with commit `c09e8ca`, the parent of the SSP-RK implementation commit `f3cacea`. Its equations and legacy fluxes are algebraically equivalent, but the refactor changed floating-point accumulation order in the energy matrix: the old expression adds the internal-energy time derivative, flux divergence, then kinetic-energy time derivative; the current expression adds the two time derivatives before adding flux divergence. It therefore does not promise bitwise reproduction. Both versions were built and tested on the same 128-cell van Leer case at CFL 0.2:

| Diagnostic | Pre-SSP version | Current legacy |
| --- | ---: | ---: |
| Density RMS after ten crossings | 0.3963952625 | 0.3963950745 |
| Maximum pressure error after ten crossings (Pa) | 54671.4757 | 54671.5065 |

After one step, density, velocity, and species were identical between these binaries; pressure differed by only 1.019e-10 Pa. After ten crossings, the maximum difference between their pressure fields was 1.457 Pa. The unstable dynamics amplify initial roundoff differences, while both versions show the same severe loss of accuracy. This behavior predates the SSP-RK refactor.

Further diagnostics identify the instability as a coupled flow problem. In `src/fluxPredictor.C`, density and `rPsi = RT` are limited independently, then multiplied to obtain face pressure. Even with constant cell pressure, `reconstruct(rho)*reconstruct(RT)` is not constant. The face states satisfy the ideal-gas EOS, but do not preserve the constant-pressure entropy equilibrium. The initial maximum face-pressure error is approximately 0.607665 Pa on 128 cells and 0.00950733 Pa on 1,024 cells. These small errors excite acoustic disturbances that the legacy forward-Euler update amplifies. The scalar TVD property of van Leer does not establish stability of these independently limited, coupled Euler equations.

Controlled OpenFOAM runs on 128 cells, each covering ten crossings, gave:

| Configuration | Advective CFL | Density RMS error | Maximum pressure error (Pa) |
| --- | ---: | ---: | ---: |
| Original entropy wave, legacy/vanLeer | 0.2 | 0.396395 | 54671.5 |
| Entropy wave with uniform species fractions, legacy/vanLeer | 0.2 | 0.396401 | 54671.2 |
| Composition-only wave with constant density and temperature, legacy/vanLeer | 0.2 | 0 | 0 |
| Original entropy wave, legacy/vanLeer | 0.05 | 0.008136 | 1071.94 |
| Original entropy wave, SSPRK2/vanLeer | 0.2 | 0.001919 | 22.08 |

Uniform composition leaves the instability essentially unchanged, while passive composition transport at constant density, pressure, and velocity remains bounded. A separate NumPy calculation of the same ideal-gas Kurganov residual also reproduces coupled forward-Euler failure without OpenFOAM time storage, chemistry, or PIMPLE. Its SSPRK2 density RMS is 0.001919147609, close to OpenFOAM's 0.001919147792. A frozen-state finite-difference Jacobian has forward-Euler amplification factors exceeding one; this is a local diagnostic, rather than a global nonlinear stability proof.

A scratch-only reconstruction variant preserved the initial pressure equilibrium by reconstructing pressure and internal-energy density coherently. It reduced the initial excitation but did not stabilize legacy: on 128 cells, maximum pressure error grew from approximately 1e-7 Pa after one crossing to 55320 Pa after ten. At 1,024 cells its final density RMS was 0.170443. Removing the deterministic pressure seed alone is insufficient because tiny perturbations still grow under the coupled legacy update.

The audit also found a separate, inherited first-step kinetic-energy history defect. Both the pre-SSP version and current legacy construct `K` without explicitly initializing `K.oldTime()`. Momentum prediction changes `K` before its first `fvc::ddt(rho,K)` call, so lazy history can capture updated kinetic energy. Initializing that history before the first update in an isolated diagnostic build reduced its one-step pressure difference from a conservative forward-Euler stage from 0.002571 Pa to 1.019e-10 Pa. The conservative single-stage calculation still becomes unstable over ten crossings, confirming that this first-step defect is separate from the sustained instability.

The [diagnostic evidence](legacyDiagnosis) includes controlled-run histories, an isolated reconstruction patch, and standalone NumPy scripts. The pre-SSP binary comparison, single-stage comparison, and kinetic-history test are recorded in `implementation_comparison_summary.json`. Run `independent_euler.py` and `pressure_seed.py` there to reproduce the independent flow and pressure-seed analyses. All solver variants used for these diagnostics were built in temporary copies; the production solver source was preserved.

The stock Foundation 14 `shockFluid` module (build `14-0dc18906914a`) was also run on all seven meshes, with Euler time integration, van Leer reconstruction, advective CFL 0.2, one outer corrector, and ten crossings. Its single-gas `pureMixture` uses the same molecular weight, heat capacity, equation of state, and zero viscosity as the two identical species. It therefore tests the same density/pressure/velocity wave; composition transport is omitted because stock `shockFluid` has no species equations.

All stock runs reached 0.02 s without aborting, but their errors grew with refinement:

| Cells | Stock shockFluid density RMS | Our legacy density RMS | Stock maximum pressure error (Pa) |
| --- | ---: | ---: | ---: |
| 16 | 0.01490145 | 0.01490145 | 1820.04 |
| 128 | 0.39639342 | 0.39639507 | 54671.58 |
| 1,024 | 0.69367727 | 0.77429091 | 96652.29 |

On 1,024 cells, stock normalized density ranged from 0.16546 to 3.27116 instead of 0.9 to 1.1. Thus stock `shockFluid` also exhibits the sustained coupled instability for this configuration. Its accurate completion is not an available control for attributing the problem to our multicomponent extension. The different late-time oscillatory fields are consistent with amplification of tiny arithmetic differences in unstable calculations. The [stock case and configuration](stockShockFluid_CFL_0.2) reproduce the stock sweep. With OpenFOAM loaded, run `./Allrun` in a copy of `case_128`. For the other meshes, set `nCells` in `system/blockMeshDict` to 16, 32, 64, 256, 512, or 1,024 and set `deltaT` in `system/controlDict` to `0.0004/nCells` seconds before running each copy. Normalize the final density by its mesh mean and compute its RMS error against `1 + 0.1 cos(2πx)` at cell centers. The multicomponent legacy and SSPRK2 entries come from the van Leer rows in the regenerated CFL 0.2 mesh table.
