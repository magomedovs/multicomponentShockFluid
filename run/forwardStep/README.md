# Forward-facing step

Adapted from OpenFOAM Foundation 14 `tutorials/shockFluid/forwardStep` for `multicomponentShockFluid`.

The original 16,128-cell mesh, normalised ideal-gas properties, Mach 3 inflow, slip step, boundary conditions, final time of 4 s, and adaptive `maxCo 0.2` control are retained. The gas is represented by one inert species, `air`, with mass fraction one. Reaction is disabled. `SSPRK43` integrates the hyperbolic terms with the tutorial's van Leer reconstruction. `diffusionTimeScheme Euler` is selected for this inviscid case with zero viscosity.

With OpenFOAM 14 loaded and the solver module built, run `./Allrun` for serial execution or `./Allrun-parallel` for two MPI ranks. `Allpre` creates the mesh and, for parallel runs, decomposes it. `Allpost` reconstructs all written nonzero times after a parallel run. Results are written every 0.1 s. Open the generated `.foam` file in ParaView to examine the step shock and its reflections. Run `./Allclean` before repeating a run.

Run `python3 plot.py` with NumPy and Matplotlib installed to reproduce three full-duration calculations and save comparison pictures. The script creates persistent case copies under `postProcessing/orderComparison`: `firstOrder` uses Euler time integration and upwind reconstruction, `spaceSecondTimeFirst` uses Euler and van Leer, and `secondOrder` uses SSPRK2 and van Leer. All three use the original mesh, final time, initial and boundary conditions, and adaptive CFL control. The original case inputs are preserved.

The saved `rho_comparison.png` and `p_comparison.png` use common colour ranges and contour levels across the three solutions, with the step masked. `density_time_difference.png` compares Euler/van Leer with SSPRK2/van Leer on a signed colour scale, showing the influence of time integration at fixed spatial reconstruction. It shows a numerical difference; assessing accuracy requires a reference solution. `comparison.json` records final field ranges or a failure status. A failed configuration keeps its solver logs and gets a labelled empty panel, while completed configurations remain available for plotting.

Use `python3 plot.py --plot-only` to redraw completed serial or parallel runs, or `python3 plot.py --parallel` to run the owned copies on two MPI ranks. The script checks an input fingerprint before reusing data. Use `--force` to rebuild its owned comparison cases after changing inputs or to retry an incomplete run. The same script can be run from another working directory because its paths are based on its location. If a configuration fails, the script writes its failure status and available comparison figures, then exits with a nonzero status.

Use `--force` after rebuilding or changing the solver module as well. The fingerprint covers the case inputs and selected schemes, so it cannot detect a changed solver binary.
