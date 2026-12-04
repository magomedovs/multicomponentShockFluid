# SSP-RK temporal convergence

This one-dimensional OpenFOAM Foundation 14 case advects a periodic entropy and composition wave through a 1 m domain ten times, ending at 0.02 s. The two species have identical thermodynamic properties, the velocity is 500 m/s, and reaction and diffusion are disabled.

Run `./Allrun` to advance the default `SSPRK2` configuration on 128 cells in 2,560 steps, or `./Allrun-parallel` to run it on two MPI ranks. `writeControl runTime` and `writeInterval 0.002` save the solution after every domain crossing through 0.02 s. The parallel launcher reconstructs all ten saved times. The final profiles are sampled at the cell centres in `postProcessing/sampleAlongLine/0.02/line.xy`. Use `./Allclean` to remove generated results before rerunning.

Run `python3 ../checkSSPRKConvergence.py` to repeat the case at 2,560, 5,120, 10,240, and 20,480 steps for `SSPRK2`, `SSPRK3`, and `SSPRK43`. The comparison uses the exact-in-time solution of the upwind spatial discretization on a fixed 128-cell mesh. This mesh retains enough wave amplitude after ten crossings to resolve the time integration error. The expected temporal orders are 2, 3, and 3.

Run `python3 plot.py` with OpenFOAM loaded and Matplotlib installed. It reruns the timestep sweep and SSPRK2 mesh sweeps from 16 to 1,024 cells at advective CFL 0.5 in temporary copies. Both `upwind` and second-order `vanLeer` reconstructions are tested. The latter uses `vanLeerV` for velocity and `vanLeer` for density, temperature and species. Each run completes ten crossings.

The script writes `profiles.png`, `convergence.png`, `temporal_convergence.csv`, and `mesh_convergence.csv` to `postProcessing/plots`. The mesh sweeps compare with continuous analytical advection. The timestep sweep uses upwind reconstruction and compares with its discrete reference to measure the SSP-RK time order. Mesh diagnostics include the reconstruction name, retained wave amplitude and phase error. Limited van Leer reconstruction can introduce small pressure and velocity errors because density and temperature are reconstructed separately.
