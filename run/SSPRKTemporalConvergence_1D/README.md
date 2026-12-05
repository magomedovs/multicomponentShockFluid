# SSP-RK temporal convergence

This one-dimensional OpenFOAM Foundation 14 case advects a periodic entropy and composition wave through a 1 m domain ten times, ending at 0.02 s. The two species have identical thermodynamic properties, the velocity is 500 m/s, and reaction and diffusion are disabled.

Run `./Allrun` to advance the default `SSPRK2` configuration on 128 cells in 2,560 steps, or `./Allrun-parallel` to run it on two MPI ranks. `writeControl runTime` and `writeInterval 0.002` save the solution after every domain crossing through 0.02 s. The parallel launcher reconstructs all ten saved times. The final profiles are sampled at the cell centres in `postProcessing/sampleAlongLine/0.02/line.xy`. Use `./Allclean` to remove generated results before rerunning.

Run `python3 ../checkSSPRKConvergence.py` to repeat the case at 2,560, 5,120, 10,240, and 20,480 steps for `Euler`, `SSPRK2`, `SSPRK3`, and `SSPRK43`. The comparison uses the exact-in-time solution of the upwind spatial discretization on a fixed 128-cell mesh. This mesh retains enough wave amplitude after ten crossings to resolve the time integration error. The expected temporal orders are 1, 2, 3, and 3.

Run `python3 plot.py` with OpenFOAM loaded and Matplotlib installed. It reruns the timestep sweep and mesh sweeps from 16 to 1,024 cells at advective CFL 0.5 in temporary copies. Both `Euler` and `SSPRK2` are tested with `upwind` and second-order `vanLeer` reconstructions. The latter uses `vanLeerV` for velocity and `vanLeer` for density, temperature and species. Each run targets ten crossings with one PIMPLE outer corrector.

Run `python3 plot.py --cfl 0.2` to repeat all these studies at the lower CFL. Mesh runs keep advective CFL at 0.2 on every grid. The fixed-mesh timestep study starts at CFL 0.2 and halves the timestep three times, using 6,400, 12,800, 25,600, and 51,200 steps on 128 cells. To run only the timestep study, use `python3 ../checkSSPRKConvergence.py --cfl 0.2`. The CFL 0.2 figures, CSV tables, and failure logs are saved in `../SSPRKConvergenceAnalysis_1D/plots/CFL_0.2`, preserving the existing CFL 0.5 results. CSV rows record the actual advective CFL of each run.

The script writes `profiles.png`, `convergence.png`, `temporal_convergence.csv`, and `mesh_convergence.csv` to `../SSPRKConvergenceAnalysis_1D/plots`. The mesh sweeps compare with continuous analytical advection. The timestep sweep uses upwind reconstruction and compares with its discrete reference to measure the time order. Mesh diagnostics include the time integrator, reconstruction name, retained wave amplitude and phase error. Limited van Leer reconstruction can introduce small pressure and velocity errors because density and temperature are reconstructed separately. If Euler with van Leer produces an inadmissible state, the plotter records the failure time and leaves the final-time error and convergence order blank.

If a run produces a negative temperature, the mesh CSV records its failed status and the time reached, and the complete solver output is saved in a `failure_*.log` file. The remaining mesh tests continue.

The [stock shockFluid comparison case](../SSPRKConvergenceAnalysis_1D/stockShockFluid_CFL_0.2/case_128) uses the same density, pressure, and velocity wave with one inert gas. Run its `Allrun` with stock OpenFOAM 14.
