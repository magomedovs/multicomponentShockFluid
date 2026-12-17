# multicomponentShockFluid
A combination of the two OpenFOAM solvers, shockFluid and multicomponentFluid.

## Build the solver

The `main` branch requires [OpenFOAM Foundation v14](https://github.com/OpenFOAM/OpenFOAM-14)
and the C++ toolchain used by that installation.

In a Bash shell, replace `/path/to/OpenFOAM-14` with your installation path.
Run these commands from the root of this repository, where `src/Make/files` is located.

```bash
source /path/to/OpenFOAM-14/etc/bashrc
cd src
wmake
```

The build produces `$FOAM_USER_LIBBIN/libmulticomponentShockFluidSolver.so`.
To use it, run `foamRun` in the same OpenFOAM environment with
`solver multicomponentShockFluid;` in the case's `system/controlDict`.
