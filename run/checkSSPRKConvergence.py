#!/usr/bin/env python3
"""Compare Euler and SSP-RK convergence on a periodic, nonreacting entropy wave."""

import argparse
import cmath
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import re
import shutil
import tempfile

from checkOperatorSplitting import check_close, check_operator_log, read_internal, run


CASE = Path(__file__).with_name("SSPRKTemporalConvergence_1D")
NX = 128
PRESSURE = 100000.0
VELOCITY = 500.0
DOMAIN_LENGTH = 1.0
CROSSINGS = 10
FINAL_TIME = CROSSINGS * DOMAIN_LENGTH / VELOCITY
GRID_SIZES = (16, 32, 64, 128, 256, 512, 1024)
SCHEMES = {"Euler": 1, "SSPRK2": 2, "SSPRK3": 3, "SSPRK43": 3}


@dataclass(frozen=True)
class Measurement:
    scheme: str
    steps: int
    centres: tuple[float, ...]
    profiles: tuple[list[float], list[float]]
    errors: tuple[float, float]
    reconstruction: str = "upwind"

    @property
    def delta_t(self):
        return FINAL_TIME / self.steps

    @property
    def density_mode(self):
        coefficient = sum((rho - 1) * cmath.exp(-1j * math.tau * x / DOMAIN_LENGTH)
                          for x, rho in zip(self.centres, self.profiles[0]))
        return 2 * coefficient / (0.1 * len(self.centres))


@dataclass(frozen=True)
class FailedMeasurement:
    scheme: str
    steps: int
    n_cells: int
    reconstruction: str
    reached_time: float
    reason: str
    log: str

    @property
    def delta_t(self):
        return FINAL_TIME / self.steps


class NumericalFailure(RuntimeError):
    def __init__(self, reason, log):
        super().__init__(reason)
        self.log = log


def wave(mode):
    """Return density and tracer mass density in units of mean density."""
    return 1 + 0.1 * mode.real, 0.4 + 0.1 * mode.imag


def analytical_profiles(positions, *, spatial_cells=None):
    if spatial_cells is None:
        eigenvalue = -1j * math.tau * VELOCITY / DOMAIN_LENGTH
    else:
        # Supersonic Kurganov selects the upwind state of this Fourier mode.
        phase = -1j * math.tau / spatial_cells
        eigenvalue = -VELOCITY * spatial_cells / DOMAIN_LENGTH * (1 - cmath.exp(phase))
    amplitude = cmath.exp(eigenvalue * FINAL_TIME)
    modes = (cmath.exp(1j * math.tau * x / DOMAIN_LENGTH) * amplitude for x in positions)
    return tuple(zip(*(wave(mode) for mode in modes)))


def set_entry(case, dictionary, name, value):
    path = case / "system" / dictionary
    contents, count = re.subn(rf"(?m)^(\s*{re.escape(name)}[ \t]+)[^;\n]+;", rf"\g<1>{value};",
                              path.read_text())
    if count != 1:
        raise ValueError(f"Expected a single {name} entry in {path}")
    path.write_text(contents)


def set_reconstruction(case, reconstruction):
    if reconstruction not in ("upwind", "vanLeer"):
        raise ValueError(f"Unsupported reconstruction {reconstruction}")
    for field in ("rho", "U", "T", "Yi"):
        scheme = "vanLeerV" if field == "U" and reconstruction == "vanLeer" else reconstruction
        set_entry(case, "fvSchemes", f"reconstruct({field})", scheme)


def build_mesh(case, n_cells):
    set_entry(case, "blockMeshDict", "nCells", n_cells)
    run(case, "blockMesh")


def steps_for_cfl(n_cells, cfl):
    """Return an integer step count giving exactly the requested advective CFL."""
    if not math.isfinite(cfl) or cfl <= 0:
        raise ValueError("CFL must be finite and positive")
    requested = CROSSINGS * n_cells / cfl
    steps = round(requested)
    if steps < 1 or not math.isclose(steps, requested, rel_tol=1e-12):
        raise ValueError(f"CFL {cfl:g} does not give an integer step count on {n_cells} cells")
    return steps


def measure(case, scheme, steps, n_cells, *, spatial_reference, reconstruction="upwind"):
    # Each measurement owns its temporary case and starts from the same fields.
    for path in case.iterdir():
        try:
            time_value = float(path.name)
        except ValueError:
            continue
        if path.is_dir() and time_value > 0:
            shutil.rmtree(path)

    set_entry(case, "controlDict", "endTime", f"{FINAL_TIME:.12g}")
    set_entry(case, "controlDict", "deltaT", f"{FINAL_TIME / steps:.12g}")
    try:
        log = run(case, "foamRun")
    except RuntimeError as error:
        log = str(error)
        failure = re.search(
            r"(?:Negative initial temperature T0:|Invalid mass or cell volume at advection stage"
            r"|Invalid density at advection stage|Invalid energy, velocity, or composition at advection"
            r"|Invalid temperature or compressibility at advection stage"
            r"|Invalid reconstructed density, p/rho or sound speed)[^\n]*",
            log,
        )
        if failure is None:
            raise
        raise NumericalFailure(failure.group(), log) from error
    times = re.findall(r"^Time = ([\d.eE+-]+)s?$", log, re.M)
    if len(times) != steps or not math.isclose(float(times[-1]), FINAL_TIME, rel_tol=1e-12):
        raise RuntimeError(f"{scheme}: expected the final time {FINAL_TIME:g}, got {times[-1:]}")
    check_operator_log(log, (("advection", 1),), FINAL_TIME / steps, steps)

    for crossing in range(1, CROSSINGS + 1):
        time_name = f"{crossing * DOMAIN_LENGTH / VELOCITY:.12g}"
        if not (case / time_name / "rho").is_file():
            raise RuntimeError(f"{scheme}: missing saved solution after crossing {crossing}")

    result = case / f"{FINAL_TIME:.12g}"
    density = read_internal(result / "rho", n_cells)
    mean_density = math.fsum(density) / n_cells
    normalised_density = [value / mean_density for value in density]
    tracer = read_internal(result / "inertA", n_cells)
    tracer_mass = [rho * fraction for rho, fraction in zip(normalised_density, tracer)]
    centres = tuple((index + 0.5) * DOMAIN_LENGTH / n_cells for index in range(n_cells))
    reference = analytical_profiles(centres, spatial_cells=n_cells if spatial_reference else None)
    profiles = normalised_density, tracer_mass
    errors = tuple(
        math.sqrt(math.fsum((value - exact)**2 for value, exact in zip(values, target)) / n_cells)
        for values, target in zip(profiles, reference)
    )
    if not all(math.isfinite(error) and error > 0 for error in errors):
        raise RuntimeError(f"{scheme}: invalid RMS errors {errors}")
    # Upwind reconstructs the constant face pressure exactly for this wave.
    # Separate limited reconstructions of rho and T introduce truncation error.
    if reconstruction == "upwind":
        check_close("pressure", read_internal(result / "p", n_cells), [PRESSURE] * n_cells, 1e-6)
        check_close("velocity", read_internal(result / "U", n_cells), [VELOCITY, 0, 0] * n_cells, 1e-8)
    check_close("species closure", [a + b for a, b in zip(tracer, read_internal(result / "inertB", n_cells))],
                [1.0] * n_cells, 1e-12)
    if not math.isclose(math.fsum(tracer_mass) / n_cells, 0.4, abs_tol=1e-10, rel_tol=0):
        raise RuntimeError(f"{scheme}: tracer mass was not conserved")
    return Measurement(scheme, steps, centres, profiles, errors, reconstruction)


@contextmanager
def study_case():
    for command in ("blockMesh", "foamRun"):
        if shutil.which(command) is None:
            raise SystemExit(f"{command} is missing. Load OpenFOAM Foundation 14 first.")

    with tempfile.TemporaryDirectory(prefix="multicomponentShockFluid-rk-") as temp_dir:
        case = Path(temp_dir)
        for directory in ("0", "constant", "system"):
            shutil.copytree(CASE / directory, case / directory,
                            ignore=shutil.ignore_patterns("polyMesh"))
        yield case


def time_study(cfl=0.5, scheme=None):
    # CFL specifies the coarsest timestep; each subsequent run halves it.
    step_counts = tuple(steps_for_cfl(NX, cfl) * 2**level for level in range(4))
    if scheme is not None and scheme not in SCHEMES:
        raise ValueError(f"Unknown time scheme {scheme}")
    selected = SCHEMES.items() if scheme is None else ((scheme, SCHEMES[scheme]),)
    with study_case() as case:
        set_reconstruction(case, "upwind")
        build_mesh(case, NX)

        for scheme, expected_order in selected:
            set_entry(case, "fvSchemes", "advectionTimeScheme", scheme)
            previous = None
            for steps in step_counts:
                point = measure(case, scheme, steps, NX, spatial_reference=True)
                rates = tuple(math.log2(old / new) for old, new in zip(previous, point.errors)) if previous else ()
                yield point, rates
                previous = point.errors
            if any(abs(rate - expected_order) > 0.12 for rate in rates):
                raise RuntimeError(f"{scheme}: expected order {expected_order}, measured {rates}")


def grid_study(reconstruction="upwind", scheme="SSPRK2", cfl=0.5):
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown time scheme {scheme}")
    with study_case() as case:
        set_reconstruction(case, reconstruction)
        set_entry(case, "fvSchemes", "advectionTimeScheme", scheme)
        for n_cells in GRID_SIZES:
            build_mesh(case, n_cells)
            # Keep U*deltaT/deltaX fixed while refining the mesh.
            steps = steps_for_cfl(n_cells, cfl)
            try:
                yield measure(case, scheme, steps, n_cells, spatial_reference=False,
                              reconstruction=reconstruction)
            except NumericalFailure as error:
                times = re.findall(r"^Time = ([\d.eE+-]+)s?$", error.log, re.M)
                yield FailedMeasurement(scheme, steps, n_cells, reconstruction,
                                        float(times[-1]) if times else 0.0, str(error), error.log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfl", type=float, default=0.5,
                        help="advective CFL of the coarsest timestep (default: 0.5)")
    args = parser.parse_args()
    print(f"{CROSSINGS} domain crossings, final time {FINAL_TIME:g} s, "
          f"coarsest CFL {args.cfl:g}", flush=True)
    print("Scheme     Steps      deltaT       rho RMS    rho order   rho*Y RMS   rho*Y order", flush=True)
    for point, rates in time_study(args.cfl):
        rho_rate, tracer_rate = [f"{rate:.3f}" for rate in rates] if rates else ["-", "-"]
        print(f"{point.scheme:9s} {point.steps:5d}   {point.delta_t:10.4e}   "
              f"{point.errors[0]:10.4e}  {rho_rate:>9s}   {point.errors[1]:10.4e}  {tracer_rate:>10s}", flush=True)


if __name__ == "__main__":
    main()
