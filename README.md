# multicomponentShockFluid
A combination of the two OpenFOAM solvers, shockFluid and multicomponentFluid.

## Operator splitting

Select the hyperbolic integrator in `system/fvSchemes` alongside `fluxScheme`.

```foam
hyperbolicTimeScheme SSPRK3;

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

The default value is `legacy`. With an SSP-RK scheme, the stock OpenFOAM Foundation 14 `foamRun` loads `multicomponentShockFluid` as usual. The module advances chemistry, if enabled, and conservative hyperbolic transport once per physical timestep. The momentum, species and thermal diffusion equations then use implicit Euler. PIMPLE outer correctors iterate those equations using the same post-advection reference state. The full Lie-split timestep is first-order in time.

The split mode supports fixed meshes with a global transient timestep and no density sources or constraints. The normal acoustic `maxCo` control applies to all three schemes. For formal hyperbolic convergence tests use periodic or time-independent boundary data. Boundary conditions that read the simulation clock see the physical end-of-step time throughout the stages.

Run the cases in `run/` with their `Allrun` scripts after building the module. For `reactingShockTube-OF14`, use `./Allrun -serial` for a single process or `./Allrun` for the configured MPI decomposition.

With OpenFOAM 14 loaded and the module built, run `python3 run/checkOperatorSplitting.py` to check the RK stage counts, implicit diffusion, and the effect of PIMPLE outer iterations.

The [SSPRKTemporalConvergence_1D](run/SSPRKTemporalConvergence_1D) case advects a smooth periodic density and composition wave with chemistry and diffusion disabled. Run `python3 run/checkSSPRKConvergence.py` to refine the timestep on the same mesh and compare with the exact evolution of the discrete spatial operator.
