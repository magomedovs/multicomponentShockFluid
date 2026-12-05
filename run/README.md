# OpenFOAM 14 cases

Build the solver from [the repository root](../README.md), load the
OpenFOAM environment, and run `./Allrun` inside a case. Use the case’s
`Allrun-parallel` where available. `reactingShockTube-OF14/Allrun` uses
its MPI decomposition by default and accepts `-serial`.

The solver reads `fluxScheme`, `advectionTimeScheme`, and
`diffusionTimeScheme` from each case’s `system/fvSchemes`. In viscous
cases, `PIMPLE.diffusionCorrectors` in `system/fvSolution` controls the
number of implicit sweeps in the full diffusion step.

| Cases | Purpose |
| --- | --- |
| [shockTube](shockTube), [forwardStep](forwardStep) | Inert shock problems with Euler and SSP-RK comparison scripts |
| [SSPRKTemporalConvergence_1D](SSPRKTemporalConvergence_1D), [SSPRKCrankNicolson_1D](SSPRKCrankNicolson_1D) | Periodic advection and advection–diffusion verification |
| [oneStepGlobal_1D](oneStepGlobal_1D), [oneStepGlobal_2D](oneStepGlobal_2D), [oneStepGlobal_2D_inviscid](oneStepGlobal_2D_inviscid) | One-step chemistry with and without viscous diffusion |
| [reactants_products_1D](reactants_products_1D), [reactingShockTube-OF14](reactingShockTube-OF14), [XuAslamStewart_1D](XuAslamStewart_1D) | Reacting-wave benchmarks |
| [burningCylinderSupersonic2D_H2Air_Global](burningCylinderSupersonic2D_H2Air_Global), [inviscid variant](burningCylinderSupersonic2D_H2Air_Global_inviscid) | Flow past a cylinder with reacting gas |

Run these checks from the repository root with the module available.

```sh
python3 run/checkOperatorSplitting.py
python3 run/checkSSPRKConvergence.py
python3 run/SSPRKCrankNicolson_1D/checkCrankNicolson.py
```

The Crank–Nicolson check requires NumPy. The temporal convergence and
order-comparison plotters require Matplotlib. The
[stock shockFluid case](SSPRKConvergenceAnalysis_1D/stockShockFluid_CFL_0.2/case_128)
uses the stock solver as a comparison.
