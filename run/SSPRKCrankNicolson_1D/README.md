# SSP-RK with Crank–Nicolson diffusion

This nonreacting, periodic 1D case combines acoustic propagation, viscous momentum diffusion, heat conduction, and species diffusion. The two species have identical ideal-gas properties. A small temperature/pressure wave starts at constant density, with a uniform 200 m/s background velocity and a sinusoidal composition profile. Viscosity is 100 Pa s to make diffusion visible over the short test interval.

Run `./Allrun` with the rebuilt module and OpenFOAM Foundation 14 loaded, or `./Allrun-parallel` for two MPI ranks. The case uses 32 cells, `SSPRK2`, `diffusionTimeScheme CrankNicolson`, 80 physical steps to 0.0001 s, and ten PIMPLE outer correctors. The implicit equations use `PBiCGStab`; a diagonal solver is insufficient for diffusion. Results are saved every ten steps, and the final profiles are sampled with `sampleAlongLine`. `./Allclean` removes generated case output.

Each timestep advances SSP-RK for half the timestep, solves full-step CN diffusion, then advances the second SSP-RK half-step. The physical `ddtSchemes` entry remains `Euler` because the module applies the CN averaging to the separate diffusion operators. Selecting `diffusionTimeScheme Euler` restores the existing sequential advection/backward-Euler diffusion composition.

Run `python3 checkCrankNicolson.py` for automated modal, conservation, outer-iteration, and temporal-convergence checks. Those checks use temporary periodic meshes and store their numerical report in [SSPRKConvergenceAnalysis_1D/CrankNicolson](../SSPRKConvergenceAnalysis_1D/CrankNicolson).

Foundation 14 verification passed for all three SSP-RK choices. The coupled wave's finest-pair temperature orders were 2.0002 for SSPRK2, 2.0002 for SSPRK3, and 2.0002 for SSPRK43; density and velocity orders were also approximately two. The periodic shear test conserved total energy to 5.9e-11 J/m³. Serial and two-rank runs agreed to roundoff, and restarting the diffusion calculation reproduced the uninterrupted result.
