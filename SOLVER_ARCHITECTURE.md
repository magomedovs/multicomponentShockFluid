# Modular multicomponent shock solver

`multicomponentShockFluid` remains a run-time-selected `basicFluidSolver`
module. The OpenFOAM 14 `foamRun` driver owns the physical time loop,
time-step adjustment, mesh hooks, model correction, function objects, and
output. The module owns the state and the sequence of operators within each
accepted step.

## Case controls

Set the flux and time schemes in `system/fvSchemes`.

```foam
fluxScheme          Kurganov;       // Kurganov, HLLC, Tadmor
advectionTimeScheme SSPRK3;         // Euler, SSPRK2, SSPRK3, SSPRK43
diffusionTimeScheme CrankNicolson;  // Euler, CrankNicolson
```

The defaults are Kurganov and Euler for both time operators.
`diffusionCorrectors` in the `PIMPLE` dictionary sets the number of coupled
sweeps in each implicit diffusion half-step. It defaults to two.
`ddtSchemes` continues to configure OpenFOAM transport-model equations.
The split flow integrators use their own time coefficients and require
global transient time stepping.

## Ownership and extension points

- `advectiveFlux` reconstructs the left and right states using the existing
  `reconstruct(rho)`, `reconstruct(U)`, `reconstruct(T)`,
  `reconstruct(e)` and species interpolation controls. Its run-time
  selection table dispatches a face kernel. Each kernel returns mass,
  momentum and total-energy fluxes, the two species transport weights,
  and a wave-speed bound for the acoustic Courant number. New Riemann
  methods register another kernel using the same inputs and outputs.
- `advanceAdvection` applies a Shu–Osher table to the densities of mass,
  momentum, total sensible energy, and species. The same stage machinery
  handles forward Euler and all SSP schemes. Species fluxes sum to the
  continuity flux through the closure species. Fluxes and primitive
  thermodynamics are rebuilt at each stage. The stage residual includes
  configured `fvModels` sources and applies `fvConstraints` to the updates.
  Source matrices are evaluated explicitly at the stage input. Field and
  matrix constraints apply to density, velocity, species, and internal energy.
- `advanceDiffusion` assembles OpenFOAM stress, species-diffusion, and heat
  matrices, with viscous work included in the total-energy balance.
  Each half-step uses its own input state and duration. Backward Euler
  weights the new endpoint by one. Crank–Nicolson caches the old spatial
  residual before any field changes and averages the two endpoints.
  Constraints apply to both matrices and resulting fields.
- `advanceChemistry` calls the selected OpenFOAM reaction model and uses
  its species and heat-release terms. Integrated OpenFOAM chemistry uses
  the physical old-time fields and is cached by physical time index.
  The module evaluates it once at the start of the flow step with the
  accepted duration. The chemistry/flow coupling is first order.
- The module publishes the ordinary registered primitive fields and the
  final `phi`. Stage data are local and do not replace physical old-time
  fields or advance the OpenFOAM time index.

## One physical time step

`preSolve` updates the acoustic Courant estimate and prepares mesh updates.
`foamRun` accepts a physical time step, increments time, and runs its mesh
and model hooks. Transport prediction precedes the split advance. The
first momentum predictor orchestrates the step with flow and
thermophysics enabled together.

```text
inviscid   chemistry(dt) → advection(dt)
viscous    chemistry(dt) → diffusion(dt/2) → advection(dt) → diffusion(dt/2)
```

The transport correctors follow the split advance under normal PIMPLE
control. Additional PIMPLE iterations do not repeat the physical advance.
The module leaves model correction and function object scheduling with
`foamRun`. The solver selects inviscid mode when the global maximum of the initial
dynamic viscosity is zero. It bypasses diffusion and transport prediction
and correction in this mode. The transport models remain registered for
reaction models and other consumers.

For static meshes and smooth autonomous flow, second-order
advection/diffusion accuracy requires SSP-RK, Crank–Nicolson, and
sufficient convergence of the implicit sweeps. Either Euler choice
limits the corresponding operator to first order. Time-dependent
boundary conditions and model sources use the physical OpenFOAM time and
follow the host model's update cadence. For mesh motion, advection uses
mesh-relative fluxes and volume-weighted stages. The split operators
use the updated face geometry. Topology and distribution updates map the
conserved fields between physical steps.

The separation of run-time flux selection from time integration follows
the organization in [blastFoam v12](https://github.com/synthetik-technologies/blastfoam/tree/v12).
The driver integration follows [OpenFOAM foamRun](https://cpp.openfoam.org/dev/foamRun_8C_source.html).
