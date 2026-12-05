# SSP-RK with Crank–Nicolson diffusion

This nonreacting, periodic 1D case combines acoustic propagation, viscous momentum diffusion, heat conduction, and species diffusion. The two species have identical ideal-gas properties. A small temperature/pressure wave starts at constant density, with a uniform 200 m/s background velocity and a sinusoidal composition profile. Viscosity is 100 Pa s to make diffusion visible over the short test interval.

Run `./Allrun` with OpenFOAM Foundation 14 and the rebuilt module, or
`./Allrun-parallel` for two MPI ranks. The case uses 32 cells,
`advectionTimeScheme SSPRK2`, and `diffusionTimeScheme CrankNicolson`.
It runs for 80 physical steps to 0.0001 s and uses four
`diffusionCorrectors` for the full diffusion step. The implicit equations use
`PBiCGStab`. The case writes every ten steps and samples the final
profiles with `sampleAlongLine`.

Each timestep advances SSPRK2 for half a step, applies Crank–Nicolson
diffusion for a full step, and advances SSPRK2 for the second half-step.
Selecting `diffusionTimeScheme Euler` uses backward Euler for the full
diffusion step. The `ddtSchemes` default is `Euler`.

Run `python3 checkCrankNicolson.py` with NumPy installed to check
diffusion-mode attenuation, total energy conservation, PIMPLE
invariance, coupled temporal convergence, and restart equivalence.
The tests write their report to
`../SSPRKConvergenceAnalysis_1D/CrankNicolson/verification.json`.
