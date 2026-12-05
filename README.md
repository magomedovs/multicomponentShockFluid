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

The following diagram shows one physical timestep of length `deltaT`, including the legacy and SSP-RK branches. Nodes include function names and source-file line references. Mermaid viewers that enable links can open the implementation by clicking a node. The outer loop and output calls refer to Foundation 14's stock `foamRun`.

```mermaid
flowchart TD
    A["Update mesh and Courant number<br/>Choose deltaT and advance physical time<br/>preSolve() / foamRun<br/>src/multicomponentShockFluid.C:410"]
    A --> B{"hyperbolicTimeScheme<br/>readHyperbolicTimeScheme()<br/>src/multicomponentShockFluid.C:52"}

    B -->|legacy| L["Start a PIMPLE outer iteration<br/>prePredictor(), legacy branch<br/>src/multicomponentShockFluid.C:448"]
    L --> L1["Reconstruct face states and fluxes<br/>fluxPredictor()<br/>src/fluxPredictor.C:30"]
    L1 --> L2["Solve continuity for density<br/>correctDensity()<br/>src/correctDensity.C:32"]
    L2 --> L3["Solve momentum<br/>Explicit advection + implicit viscosity<br/>momentumPredictor()<br/>src/momentumPredictor.C:32"]
    L3 --> L4["Evaluate chemistry<br/>thermophysicalPredictor(), reaction->correct()<br/>src/thermophysicalPredictor.C:100"]
    L4 --> L5["Solve species<br/>Advection + reaction + diffusion<br/>thermophysicalPredictor(), species loop<br/>src/thermophysicalPredictor.C:105"]
    L5 --> L6["Solve energy<br/>Advection + heat release + conduction + viscous work<br/>thermophysicalPredictor(), energy equation<br/>src/thermophysicalPredictor.C:160"]
    L6 --> L7["Update thermodynamics and pressure<br/>thermo.correct() / pressureCorrector()<br/>src/pressureCorrector.C:30"]
    L7 --> L8{"More outer iterations?<br/>pimple.loop()<br/>foamRun.C:134"}
    L8 -->|Yes| L
    L8 -->|No| W["Write results<br/>runTime.write()<br/>foamRun.C:193"]

    B -->|"SSPRK2 / SSPRK3 / SSPRK43"| S["First PIMPLE iteration only<br/>Save physical old-time fields<br/>prePredictor(), firstIter()<br/>src/multicomponentShockFluid.C:448"]
    S --> C{"Chemistry enabled?<br/>advanceSplitChemistry(), type check<br/>src/thermophysicalPredictor.C:64"}
    C -->|Yes| C1["Chemistry update over deltaT<br/>Solve species reaction equations<br/>Solve energy with heat release<br/>Update thermodynamics and pressure<br/>advanceSplitChemistry()<br/>src/thermophysicalPredictor.C:64"]
    C -->|No| D
    C1 --> D{"diffusionTimeScheme<br/>readDiffusionTimeScheme()<br/>src/multicomponentShockFluid.C:95"}

    D -->|Euler| H1["SSP-RK hyperbolic update over deltaT<br/>advanceHyperbolic(deltaT)<br/>src/advanceHyperbolic.C:32"]
    H1 --> E1["Save fixed post-advection reference<br/>prePredictor(), splitDdt snapshots<br/>src/multicomponentShockFluid.C:475"]
    E1 --> P1["PIMPLE transport iterations<br/>Backward-Euler diffusion<br/>momentumPredictor()<br/>thermophysicalPredictor()<br/>src/momentumPredictor.C:32"]
    P1 --> F["Refresh fluxes and clear timestep caches<br/>postSolve()<br/>src/multicomponentShockFluid.C:529"]

    D -->|CrankNicolson| H2["SSP-RK hyperbolic update over deltaT/2<br/>advanceHyperbolic(deltaT/2)<br/>src/advanceHyperbolic.C:32"]
    H2 --> E2["Save fixed reference<br/>Cache initial diffusion residuals once<br/>cacheDiffusionStart()<br/>src/cacheDiffusionStart.C:10"]
    E2 --> P2["PIMPLE transport iterations<br/>Crank-Nicolson diffusion over deltaT<br/>momentumPredictor()<br/>thermophysicalPredictor()<br/>src/momentumPredictor.C:32"]
    P2 --> H3["After the PIMPLE loop<br/>SSP-RK hyperbolic update over deltaT/2<br/>postSolve() calls advanceHyperbolic()<br/>src/multicomponentShockFluid.C:529"]
    H3 --> F
    F --> W

    %% Source links for the labelled diagram nodes.
    click A "src/multicomponentShockFluid.C#L410" "Open implementation"
    click B "src/multicomponentShockFluid.C#L52" "Open implementation"
    click L "src/multicomponentShockFluid.C#L448" "Open implementation"
    click L1 "src/fluxPredictor.C#L30" "Open implementation"
    click L2 "src/correctDensity.C#L32" "Open implementation"
    click L3 "src/momentumPredictor.C#L32" "Open implementation"
    click L4 "src/thermophysicalPredictor.C#L100" "Open implementation"
    click L5 "src/thermophysicalPredictor.C#L105" "Open implementation"
    click L6 "src/thermophysicalPredictor.C#L160" "Open implementation"
    click L7 "src/pressureCorrector.C#L30" "Open implementation"
    click S "src/multicomponentShockFluid.C#L448" "Open implementation"
    click C "src/thermophysicalPredictor.C#L64" "Open implementation"
    click C1 "src/thermophysicalPredictor.C#L64" "Open implementation"
    click D "src/multicomponentShockFluid.C#L95" "Open implementation"
    click H1 "src/advanceHyperbolic.C#L32" "Open implementation"
    click E1 "src/multicomponentShockFluid.C#L475" "Open implementation"
    click P1 "src/momentumPredictor.C#L32" "Open implementation"
    click F "src/multicomponentShockFluid.C#L529" "Open implementation"
    click H2 "src/advanceHyperbolic.C#L32" "Open implementation"
    click E2 "src/cacheDiffusionStart.C#L10" "Open implementation"
    click P2 "src/momentumPredictor.C#L32" "Open implementation"
    click H3 "src/multicomponentShockFluid.C#L529" "Open implementation"
    click L8 "https://cpp.openfoam.org/v14/foamRun_8C_source.html#l00134" "Open Foundation 14 foamRun"
    click W "https://cpp.openfoam.org/v14/foamRun_8C_source.html#l00193" "Open Foundation 14 foamRun"
```

The SSP-RK transport block executes the following sequence on every outer iteration. Density stays fixed during this block. Transport prediction and correction follow the PIMPLE controls.

```text
PIMPLE transport iteration
|
|-- If viscous and requested by PIMPLE
|   `-- Predict transport properties
|
|-- Solve momentum U [momentumPredictor.C:32]
|   |-- Anchored time derivative
|   |-- fvModels sources and fvConstraints
|   `-- If viscous, include viscous stress
|
|-- Update kinetic energy K [momentumPredictor.C:87]
|
|-- Solve independent species Yi [thermophysicalPredictor.C:105]
|   |-- Anchored time derivative
|   |-- fvModels sources and fvConstraints
|   `-- If viscous, include species diffusion
|
|-- Close composition so that sum(Yi) = 1 [closeSplitComposition(), thermophysicalPredictor.C:34]
|
|-- Solve internal energy e [thermophysicalPredictor.C:160]
|   |-- Anchored internal- and kinetic-energy time derivatives
|   |-- fvModels sources and fvConstraints
|   `-- If viscous, include heat conduction and viscous work
|
|-- Update temperature and thermodynamics [thermophysicalPredictor.C:212]
|-- Update pressure [pressureCorrector.C:30]
|
`-- If viscous and requested by PIMPLE
    `-- Correct transport models [multicomponentShockFluid.C:511,520]
```

Each hyperbolic update contains its own RK stage loop. `rho*E` denotes total energy density, including kinetic energy.

```text
For each SSP-RK stage [advanceHyperbolic.C:142]
|-- Reconstruct face states and calculate fluxes [fluxPredictor.C:30]
|-- Explicitly update rho, rho*U, rho*E, and rho*Yi [advanceHyperbolic.C:152]
|-- Recover U, e, and Yi from the conservative fields [advanceHyperbolic.C:219]
`-- Update boundary conditions, thermodynamics, and pressure [refreshState(), advanceHyperbolic.C:85]
```

In the inviscid SSP-RK case, the transport matrices still get solved. With no other sources or constraints, they preserve the fixed reference state. Chemistry runs independently of the viscosity flag. With Euler diffusion, this gives one full hyperbolic update. With Crank-Nicolson diffusion, the current implementation retains two hyperbolic half-steps with an identity transport step between them.

The Crank-Nicolson branch uses Strang splitting for advection and diffusion. Chemistry is a separate full-step update before that sequence. The following references map the diagram stages to their implementation on `operator-splitting-ssp-rk`.

| Diagram stage | Code reference |
| --- | --- |
| Read the hyperbolic scheme and choose legacy or SSP-RK | [readHyperbolicTimeScheme()](src/multicomponentShockFluid.C#L52), [splitEnabled()](src/multicomponentShockFluid.C#L88) |
| Read the diffusion scheme and select its implicit weight | [readDiffusionTimeScheme()](src/multicomponentShockFluid.C#L95), [diffusionWeight()](src/multicomponentShockFluid.C#L127) |
| Classify the flow as inviscid using the global initial viscosity | [Constructor viscosity check](src/multicomponentShockFluid.C#L290) |
| Update the Courant number and mesh before the timestep | [preSolve()](src/multicomponentShockFluid.C#L410) |
| Enter the legacy or SSP branch, save old-time fields, advance chemistry and the first hyperbolic step | [prePredictor()](src/multicomponentShockFluid.C#L448) |
| Reconstruct face states and calculate mass flux | [fluxPredictor()](src/fluxPredictor.C#L30) |
| Calculate momentum, species, and energy fluxes | [momentumFlux()](src/fluxPredictor.C#L132), [speciesFlux()](src/fluxPredictor.C#L141), [energyFlux()](src/fluxPredictor.C#L156) |
| Solve continuity in the legacy branch | [correctDensity()](src/correctDensity.C#L32) |
| Integrate split chemistry and apply species conversion and heat release | [advanceSplitChemistry()](src/thermophysicalPredictor.C#L64) |
| Select RK coefficients and advance conservative variables through the RK stages | [advanceHyperbolic()](src/advanceHyperbolic.C#L32) |
| Cache the initial CN momentum, species, and energy residuals once | [cacheDiffusionStart()](src/cacheDiffusionStart.C#L10) |
| Solve momentum with the relevant advection, viscous, source, and constraint terms | [momentumPredictor()](src/momentumPredictor.C#L32) |
| Solve species and energy, including the legacy reaction terms and conditional diffusion | [thermophysicalPredictor()](src/thermophysicalPredictor.C#L96) |
| Close the split composition | [closeSplitComposition()](src/thermophysicalPredictor.C#L34) |
| Update pressure from density and thermodynamic compressibility | [pressureCorrector()](src/pressureCorrector.C#L30) |
| Predict and correct transport properties when viscous | [Transport predictor/corrector hooks](src/multicomponentShockFluid.C#L493) |
| Apply the second CN hyperbolic half-step after PIMPLE, refresh fluxes, and clear caches | [postSolve()](src/multicomponentShockFluid.C#L529) |

Run the cases in `run/` with their `Allrun` scripts after building the module. For `reactingShockTube-OF14`, use `./Allrun -serial` for a single process or `./Allrun` for the configured MPI decomposition.

The [shockTube](run/shockTube) and [forwardStep](run/forwardStep) cases adapt the OpenFOAM Foundation 14 shock-fluid tutorials to a single inert species with SSPRK43. Run `./Allrun` in either case for serial execution or `./Allrun-parallel` for two MPI ranks.

With OpenFOAM 14 loaded and the module built, run `python3 run/checkOperatorSplitting.py` to check the RK stage counts, implicit diffusion, and the effect of PIMPLE outer iterations.

Run `python3 run/SSPRKCrankNicolson_1D/checkCrankNicolson.py` (requires NumPy) to check CN modal attenuation, viscous-work energy conservation, PIMPLE invariance, and second-order temporal convergence of a coupled acoustic/thermal wave against the exact linearised discrete spatial operator. The report is saved in `run/SSPRKConvergenceAnalysis_1D/CrankNicolson`. The [SSPRKCrankNicolson_1D](run/SSPRKCrankNicolson_1D) case provides serial and parallel launchers with CN enabled.

The [SSPRKTemporalConvergence_1D](run/SSPRKTemporalConvergence_1D) case advects a smooth periodic density and composition wave with chemistry and diffusion disabled. Run `python3 run/checkSSPRKConvergence.py` to refine the timestep on the same mesh and compare with the exact evolution of the discrete spatial operator.
