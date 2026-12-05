#!/usr/bin/env python3
"""Run and plot spatial and temporal order comparisons for forwardStep.

Run with OpenFOAM 14, the rebuilt solver module, NumPy and Matplotlib loaded.
The original case supplies the mesh, gas properties and initial/boundary data.
Each calculation owns a persistent copy under postProcessing/orderComparison.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASE = Path(__file__).resolve().parent
OUTPUT = CASE / "postProcessing/orderComparison"
CONFIGURATIONS = (
    ("firstOrder", "legacy", "upwind", "First order: Euler / upwind"),
    ("spaceSecondTimeFirst", "legacy", "vanLeer", "Second-order space, first-order time: Euler / van Leer"),
    ("secondOrder", "SSPRK2", "vanLeer", "Second order: SSPRK2 / van Leer"),
)
MARKER = ".orderComparison.json"


def input_files():
    """List the inputs copied into each run, excluding generated mesh data."""
    files = []
    for directory in ("0", "constant", "system"):
        files.extend(path for path in (CASE / directory).rglob("*")
                     if path.is_file() and "polyMesh" not in path.relative_to(CASE).parts)
    files.extend(path for path in CASE.glob("All*") if path.is_file())
    return sorted(files)


def fingerprint(scheme, reconstruction, parallel):
    """Detect changed physical inputs or comparison settings before reuse."""
    digest = hashlib.sha256()
    for path in input_files():
        digest.update(str(path.relative_to(CASE)).encode())
        digest.update(path.read_bytes())
    settings = dict(version=1, scheme=scheme, reconstruction=reconstruction,
                    diffusion="Euler", parallel=parallel)
    digest.update(json.dumps(settings, sort_keys=True).encode())
    return dict(owner="forwardStep/plot.py", fingerprint=digest.hexdigest(), **settings)


def set_entry(path, name, value):
    text, count = re.subn(rf"(?m)^(\s*{re.escape(name)}\s+)[^;\n]+;",
                          rf"\g<1>{value};", path.read_text())
    if count != 1:
        raise RuntimeError(f"Expected one {name} entry in {path}")
    path.write_text(text)


def prepare_run(name, scheme, reconstruction, args):
    destination = OUTPUT / name
    expected = fingerprint(scheme, reconstruction, args.parallel)
    if destination.exists():
        marker = destination / MARKER
        if not marker.is_file():
            raise RuntimeError(f"{destination} has no ownership marker; move it before running this script")
        actual = json.loads(marker.read_text())
        if actual.get("owner") != expected["owner"]:
            raise RuntimeError(f"Unexpected ownership marker in {destination}")
        if args.plot_only:
            expected = fingerprint(scheme, reconstruction, actual.get("parallel", False))
        if args.force:
            shutil.rmtree(destination)
        elif actual != expected:
            raise RuntimeError(f"Inputs changed for {name}; use --force to rebuild its owned case copy")
        else:
            return destination
    if args.plot_only:
        raise RuntimeError(f"{name} has no reusable results; run without --plot-only first")
    destination.mkdir(parents=True)
    # Write ownership before copying so a failed copy can be safely retried.
    (destination / MARKER).write_text(json.dumps(expected, indent=2) + "\n")
    for path in input_files():
        target = destination / path.relative_to(CASE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    schemes = destination / "system/fvSchemes"
    set_entry(schemes, "hyperbolicTimeScheme", scheme)
    set_entry(schemes, "diffusionTimeScheme", "Euler")
    for field in ("rho", "U", "T", "Yi"):
        selected = "vanLeerV" if field == "U" and reconstruction == "vanLeer" else reconstruction
        set_entry(schemes, f"reconstruct({field})", selected)
    return destination


def final_time(case):
    text = (case / "system/controlDict").read_text()
    match = re.search(r"(?m)^\s*endTime\s+([^;]+);", text)
    return float(match.group(1))


def completed_time(case):
    directories = []
    for path in case.iterdir():
        if path.is_dir():
            try:
                directories.append((float(path.name), path))
            except ValueError:
                pass
    if not directories:
        return None
    value, directory = max(directories)
    if not math.isclose(value, final_time(case), rel_tol=1e-8, abs_tol=1e-12):
        return None
    return directory if all((directory / name).is_file() for name in ("rho", "p", "T", "air")) else None


def command(case, arguments, log_name):
    """Keep full utility output in the owned case, including on failure."""
    print(f"{case.name}: {' '.join(arguments)}", flush=True)
    with (case / log_name).open("w") as log:
        result = subprocess.run(arguments, cwd=case, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed in {case}; inspect {log_name}")


def run_case(case, args):
    result = completed_time(case)
    if result is None:
        if args.plot_only:
            raise RuntimeError(f"{case} has no complete final-time solution")
        # A partial calculation can leave RunFunctions logs that suppress a rerun.
        # Require a deliberate --force rebuild instead of treating it as complete.
        if (case / "log.foamRun").exists():
            raise RuntimeError(f"Partial run in {case}; use --force to rerun its owned copy")
        command(case, ["./Allrun-parallel" if args.parallel else "./Allrun"], "log.comparison")
        result = completed_time(case)
        if result is None:
            raise RuntimeError(f"{case} did not write the configured final time")
    if not (result / "C").is_file():
        if args.plot_only:
            raise RuntimeError(f"Cell centres missing in {case}; run without --plot-only once")
        command(case, ["foamPostProcess", "-func", "writeCellCentres", "-latestTime"], "log.cellCentres")
    return result


def read_field(path, cells=None):
    """Read an ASCII OpenFOAM scalar/vector internal field into an array."""
    text = path.read_text()
    match = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if match:
        data = np.fromstring(match.group(1).replace("(", " ").replace(")", " "), sep=" ")
        if cells is None:
            raise RuntimeError(f"Cell count needed for uniform field {path}")
        return np.tile(data, (cells, 1)).squeeze()
    match = re.search(r"internalField\s+nonuniform\s+List<(scalar|vector)>\s+(\d+)\s*\((.*?)\)\s*;", text, re.S)
    if not match:
        raise RuntimeError(f"Expected ASCII internal field in {path}")
    components = 3 if match.group(1) == "vector" else 1
    count = int(match.group(2))
    data = np.fromstring(match.group(3).replace("(", " ").replace(")", " "), sep=" ")
    if data.size != count * components or (cells is not None and count != cells):
        raise RuntimeError(f"Unexpected field size in {path}")
    return data.reshape(count, components).squeeze()


def load_solution(directory):
    centres = read_field(directory / "C")
    if centres.ndim != 2 or centres.shape[1] != 3 or not np.all(np.isfinite(centres)):
        raise RuntimeError(f"Expected vector cell centres in {directory}")
    fields = {name: read_field(directory / name, len(centres)) for name in ("rho", "U", "p", "T", "air")}
    for name, values in fields.items():
        if not np.all(np.isfinite(values)) or (name != "U" and np.min(values) <= 0):
            raise RuntimeError(f"Invalid {name} field in {directory}")
    if np.max(np.abs(fields["air"] - 1)) > 1e-12:
        raise RuntimeError(f"Expected a single inert species in {directory}")
    return centres, fields


def grid(centres, values):
    """Place cell data on the tutorial's Cartesian grid, masking the step."""
    x = np.unique(centres[:, 0])
    y = np.unique(centres[:, 1])
    if not np.allclose(np.diff(x), np.diff(x)[0]) or not np.allclose(np.diff(y), np.diff(y)[0]):
        raise RuntimeError("The comparison plot expects the tutorial's uniform Cartesian mesh")
    data = np.ma.masked_all((len(y), len(x)))
    # Initialise the masked storage as Matplotlib may normalise its backing
    # values while mapping colours, even though those cells stay invisible.
    data.data.fill(0)
    i = np.searchsorted(x, centres[:, 0])
    j = np.searchsorted(y, centres[:, 1])
    if len(set(zip(i, j))) != len(values):
        raise RuntimeError("Expected one cell through the empty direction")
    data[j, i] = values
    return x, y, data


def plot_solutions(solutions):
    if not solutions:
        for field in ("rho", "p"):
            (OUTPUT / f"{field}_comparison.png").unlink(missing_ok=True)
        print("No configuration reached the requested final time", flush=True)
        return
    for field, title in (("rho", "Density"), ("p", "Pressure")):
        minimum = min(float(values[field].min()) for _, values in solutions.values())
        maximum = max(float(values[field].max()) for _, values in solutions.values())
        levels = np.linspace(minimum, maximum, 24)
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), layout="constrained")
        for axis, (name, _, _, label) in zip(axes, CONFIGURATIONS):
            if name not in solutions:
                axis.text(.5, .5, "No validated final-time solution\nSee failure.json and solver logs",
                          transform=axis.transAxes, ha="center", va="center")
                axis.set(title=label, xlabel="x", ylabel="y", xlim=(0, 3), ylim=(0, 1), aspect="equal")
                continue
            centres, values = solutions[name]
            x, y, data = grid(centres, values[field])
            # Missing cells below the step are masked, preventing interpolation
            # through the solid obstacle or drawing values inside the step.
            image = axis.pcolormesh(x, y, data, shading="nearest", cmap="viridis",
                                   vmin=minimum, vmax=maximum)
            axis.contour(x, y, data, levels=levels[1:-1], colors="black", linewidths=.35)
            axis.plot([0, .6, .6, 3], [0, 0, .2, .2], color="black", lw=1)
            axis.set(title=label, xlabel="x", ylabel="y", xlim=(0, 3), ylim=(0, 1), aspect="equal")
        fig.colorbar(image, ax=axes, label=title, shrink=.9)
        fig.suptitle(f"Forward-facing step at t = {final_time(CASE):g} s — {title.lower()}")
        fig.savefig(OUTPUT / f"{field}_comparison.png", dpi=180)
        plt.close(fig)


def plot_time_difference(solutions):
    """Compare time integrators while holding the van Leer reconstruction fixed."""
    if not all(name in solutions for name in ("spaceSecondTimeFirst", "secondOrder")):
        (OUTPUT / "density_time_difference.png").unlink(missing_ok=True)
        return
    centres, first = solutions["spaceSecondTimeFirst"]
    second_centres, second = solutions["secondOrder"]
    if not np.allclose(centres, second_centres, rtol=0, atol=1e-12):
        raise RuntimeError("Matching cell centres are required for the time-order difference")
    difference = first["rho"] - second["rho"]
    x, y, data = grid(centres, difference)
    limit = max(float(np.max(np.abs(difference))), np.finfo(float).eps)
    fig, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    image = axis.pcolormesh(x, y, data, shading="nearest", cmap="RdBu_r", vmin=-limit, vmax=limit)
    axis.plot([0, .6, .6, 3], [0, 0, .2, .2], color="black", lw=1)
    axis.set(title=f"Density difference at t = {final_time(CASE):g} s: Euler/van Leer − SSPRK2/van Leer",
             xlabel="x", ylabel="y", xlim=(0, 3), ylim=(0, 1), aspect="equal")
    fig.colorbar(image, ax=axis, label="Difference in numerical density")
    fig.savefig(OUTPUT / "density_time_difference.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="reuse completed cases and saved cell centres")
    parser.add_argument("--force", action="store_true", help="rebuild only this script's owned comparison cases")
    parser.add_argument("--parallel", action="store_true", help="run each calculation using Allrun-parallel")
    args = parser.parse_args()
    if args.plot_only and args.force:
        parser.error("--plot-only and --force cannot be combined")
    solutions = {}
    failures = {}
    for name, scheme, reconstruction, _ in CONFIGURATIONS:
        case = prepare_run(name, scheme, reconstruction, args)
        failure_path = case / "failure.json"
        if args.plot_only and failure_path.is_file() and completed_time(case) is None:
            failures[name] = json.loads(failure_path.read_text())
            continue
        try:
            solutions[name] = load_solution(run_case(case, args))
            failure_path.unlink(missing_ok=True)
        except (RuntimeError, OSError, ValueError) as error:
            if args.plot_only:
                raise
            failures[name] = dict(status="failed", requested_final_time=final_time(case), reason=str(error))
            failure_path.write_text(json.dumps(failures[name], indent=2) + "\n")
            print(f"{name} failed: {error}", flush=True)
    plot_solutions(solutions)
    plot_time_difference(solutions)
    summary = {name: dict(status="completed", final_time=final_time(CASE),
                         ranges={field: dict(min=float(data.min()), max=float(data.max()))
                                 for field, data in values.items()})
               for name, (_, values) in solutions.items()}
    summary.update(failures)
    (OUTPUT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved comparison figures and ranges in {OUTPUT}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
