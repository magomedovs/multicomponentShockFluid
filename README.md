# multicomponentShockFluid

Density-based OpenFOAM 14 solver module for multicomponent reacting flow.

Build the library in an OpenFOAM 14 environment.

```sh
cd src
wmake libso
```

Select `multicomponentShockFluid` in the case's `system/controlDict` and
run `foamRun`. Set `fluxScheme`, `advectionTimeScheme`, and
`diffusionTimeScheme` in `system/fvSchemes`. The built-in defaults are
Kurganov for fluxes and Euler for both time operators.

[Solver architecture and case controls](SOLVER_ARCHITECTURE.md)

[Example cases and verification scripts](run/README.md)
