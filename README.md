# multicomponentShockFluid
A combination of the two OpenFOAM solvers, shockFluid and multicomponentFluid.

## Operator splitting

Select the hyperbolic integrator in `system/fvSchemes` alongside `fluxScheme`.

```foam
hyperbolicTimeScheme SSPRK3;
diffusionTimeScheme CrankNicolson;

ddtSchemes
{
    default Euler;
}
```

| `hyperbolicTimeScheme` | Stages | Order of the hyperbolic update |
| --- | ---: | ---: |
| `SSPRK2` | 2 | 2 |
| `SSPRK3` | 3 | 3 |
| `SSPRK43` | 4 | 3 |

The default hyperbolic scheme is `legacy`. With an SSP-RK scheme, the stock OpenFOAM Foundation 14 `foamRun` loads `multicomponentShockFluid` as usual. Select diffusion integration separately using `diffusionTimeScheme`:

| `diffusionTimeScheme` | Composition of one physical timestep | Temporal order without chemistry |
| --- | --- | ---: |
| `Euler` (default) | SSP-RK full step, then backward-Euler diffusion | 1 |
| `CrankNicolson` | SSP-RK half-step, full CN diffusion step, SSP-RK half-step | 2 |

Crank–Nicolson uses equal weights for the initial and final parabolic operators, including viscous stress, heat conduction, species diffusion, viscous work, and `fvModels` sources. The initial residuals and reference fields are saved once per physical timestep. PIMPLE outer correctors converge the same diffusion step; they do not repeat diffusion or either hyperbolic half-step. Use sufficient outer correctors to converge nonlinear coefficients and the explicitly evaluated parts of the transport operators.

Keep `ddtSchemes` set to `Euler` even when choosing `diffusionTimeScheme CrankNicolson`. The module constructs the split CN update explicitly; OpenFOAM's physical time history is used only to assemble the anchored time derivative. Setting the physical `ddtSchemes` to `CrankNicolson` or `backward` is rejected. The separate CN selector requires an SSP-RK hyperbolic scheme.

Chemistry retains its existing integration ahead of the advection–diffusion composition. CN does not make the complete reacting timestep second order: chemistry would also need compatible symmetric, second-order integration. The second-order advection–diffusion statement assumes smooth solutions, autonomous models, time-independent boundary data, and converged implicit solves.

The split mode supports fixed meshes with a global transient timestep and no density sources or constraints. The normal acoustic `maxCo` control applies to all three schemes. For formal hyperbolic convergence tests use periodic or time-independent boundary data. Boundary conditions that read the simulation clock see the physical end-of-step time throughout the stages.

Run the cases in `run/` with their `Allrun` scripts after building the module. For `reactingShockTube-OF14`, use `./Allrun -serial` for a single process or `./Allrun` for the configured MPI decomposition.

The [shockTube](run/shockTube) and [forwardStep](run/forwardStep) cases adapt the OpenFOAM Foundation 14 shock-fluid tutorials to a single inert species with SSPRK43. Run `./Allrun` in either case for serial execution or `./Allrun-parallel` for two MPI ranks.

With OpenFOAM 14 loaded and the module built, run `python3 run/checkOperatorSplitting.py` to check the RK stage counts, implicit diffusion, and the effect of PIMPLE outer iterations.

Run `python3 run/SSPRKCrankNicolson_1D/checkCrankNicolson.py` (requires NumPy) to check CN modal attenuation, viscous-work energy conservation, PIMPLE invariance, and second-order temporal convergence of a coupled acoustic/thermal wave against the exact linearised discrete spatial operator. The report is saved in `run/SSPRKConvergenceAnalysis_1D/CrankNicolson`. The [SSPRKCrankNicolson_1D](run/SSPRKCrankNicolson_1D) case provides serial and parallel launchers with CN enabled.

The [SSPRKTemporalConvergence_1D](run/SSPRKTemporalConvergence_1D) case advects a smooth periodic density and composition wave with chemistry and diffusion disabled. Run `python3 run/checkSSPRKConvergence.py` to refine the timestep on the same mesh and compare with the exact evolution of the discrete spatial operator.
