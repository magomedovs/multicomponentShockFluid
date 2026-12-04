#!/usr/bin/env python3
"""Run the periodic-wave benchmark and plot profiles and convergence.

Run ``python3 plot.py`` with OpenFOAM Foundation 14 and Matplotlib available.
This launches fresh solver runs in temporary case copies, so it can take time.
The original case fields and dictionaries are preserved. Figures, CSV tables,
and logs of failed mesh runs are written to the sibling analysis directory,
../SSPRKConvergenceAnalysis_1D/plots.

Two studies answer different questions:
* Timestep refinement uses a fixed mesh and an exact-in-time solution of the
  upwind spatial discretization to isolate time integration error.
* Mesh refinement holds advective CFL = U*deltaT/deltaX fixed and compares
  against continuous analytical advection, measuring the combined error.

The shared helper in ../checkSSPRKConvergence.py defines the crossing count,
final time, mesh sizes, timesteps, and solver checks used by both studies.
Use ``--cfl 0.2`` to run the additional CFL study. The default is 0.5.
"""

import argparse
import cmath
import csv
import math
from pathlib import Path
import sys

import matplotlib

# Save PNG files without needing a display, including during Docker runs.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

CASE = Path(__file__).resolve().parent
ANALYSIS = CASE.with_name("SSPRKConvergenceAnalysis_1D")
# Locate the shared benchmark helper regardless of the working directory.
sys.path.insert(0, str(CASE.parent))
from checkSSPRKConvergence import (
    CROSSINGS, FINAL_TIME, NX, FailedMeasurement, analytical_profiles, grid_study, time_study,
)


COLORS = {"legacy": "#777777", "SSPRK2": "#0072B2", "SSPRK3": "#D55E00", "SSPRK43": "#009E73"}
# Each key selects a (time integrator, face reconstruction) mesh sweep.
# Dictionary order also determines the order of the runs and legend entries.
SPATIAL_COLORS = {
    ("SSPRK2", "upwind"): "#0072B2",
    ("SSPRK2", "vanLeer"): "#D55E00",
    ("legacy", "upwind"): "#777777",
    ("legacy", "vanLeer"): "#CC79A7",
}


def plot_profiles(spatial, output, cfl=0.5, *, zoom=False):
    """Overlay the finest completed mesh in each sweep on the exact wave.

    spatial maps (integrator, reconstruction) to measurements in increasing
    mesh size. profiles[0] is rho/mean(rho), and profiles[1] is rho*Y_A/mean(rho).
    zoom limits the axes to the analytical ranges with 10% padding. All curves
    remain plotted and listed in the legend. Return whether any finest-mesh
    profile extends outside these bounds and would benefit from a zoom view.
    """
    # A smooth plotting grid for the continuous solution, independent of the
    # numerical meshes. Both fields are evaluated at FINAL_TIME by the helper.
    x = [index / 512 for index in range(513)]
    continuous = analytical_profiles(x)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    title = f"Periodic wave after {CROSSINGS} crossings, t = {FINAL_TIME:g} s, CFL {cfl:g}"
    if zoom:
        title += "\nZoom near analytical range (curves outside this range are clipped)"
    fig.suptitle(title, fontsize=11 if zoom else 12)
    needs_zoom = False

    for field, (axis, label) in enumerate(zip(axes, (r"$\rho/\bar\rho$", r"$\rho Y_A/\bar\rho$"))):
        lower, upper = min(continuous[field]), max(continuous[field])
        padding = 0.1 * (upper - lower)
        bounds = lower - padding, upper + padding
        axis.plot(x, continuous[field], color="#222222", label="Analytical advection")
        for key, points in spatial.items():
            scheme, reconstruction = key
            if not points:
                # Show an all-failed sweep in the legend without inventing data.
                axis.plot([], [], color=SPATIAL_COLORS[key], marker="x", ls="none",
                          label=f"{scheme}, {reconstruction} failed")
                continue
            fine = points[-1]
            needs_zoom |= min(fine.profiles[field]) < bounds[0] or max(fine.profiles[field]) > bounds[1]
            # Keep large oscillations visible as a faint background in the zoom
            # so the accurate solutions and their small differences remain clear.
            outside = min(fine.profiles[field]) < bounds[0] or max(fine.profiles[field]) > bounds[1]
            axis.plot(fine.centres, fine.profiles[field], color=SPATIAL_COLORS[key],
                      ls="--", alpha=0.2 if zoom and outside else 1,
                      zorder=1 if outside else 2,
                      label=f"{scheme}, {reconstruction}, {len(fine.centres):,} cells")
        axis.set(xlabel="Position x (m)", ylabel=label, xlim=(0, 1))
        if zoom:
            # Keep full excursions in profiles.png and make small differences
            # around the exact wave visible in the additional zoomed figure.
            axis.set_ylim(bounds)
        axis.grid(alpha=0.25)

    axes[0].legend(frameon=zoom, framealpha=0.95, loc="best", fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return needs_zoom


def plot_convergence(temporal, spatial, output, cfl=0.5):
    """Plot density RMS errors and label the finest-pair observed orders.

    temporal contains (measurement, rates) pairs. Each measurement's errors
    and each rates tuple contain density first and tracer mass density second.
    The CSV tables below retain both fields, while this figure shows density.
    """
    fig, (time_axis, grid_axis) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

    # On a log-log plot, error proportional to deltaT**p has slope p.
    # time_study supplies rates from successive timestep halvings.
    for scheme, color in COLORS.items():
        points = [(point, rates) for point, rates in temporal if point.scheme == scheme]
        time_axis.loglog([point.delta_t for point, _ in points],
                         [point.errors[0] for point, _ in points], "o-", color=color,
                         label=f"{scheme}, order {points[-1][1][0]:.3f}")

    rk2 = [point for point, _ in temporal if point.scheme == "SSPRK2"]
    coarse, fine = rk2[0], rk2[-1]
    # Dotted lines are visual slope guides, not fits to the measured errors.
    # Their vertical offsets are chosen only to keep the figure readable.
    for order, scale in ((2, 1.8), (3, 0.006)):
        time_steps = (fine.delta_t, coarse.delta_t)
        time_axis.loglog(time_steps, [scale * coarse.errors[0] * (dt / coarse.delta_t)**order
                                     for dt in time_steps], "k:", alpha=0.55,
                         label=rf"$O(\Delta t^{order})$")

    for key, points in spatial.items():
        scheme, reconstruction = key
        if not points:
            grid_axis.plot([], [], color=SPATIAL_COLORS[key], marker="x", ls="none",
                           label=f"{scheme}, {reconstruction} failed")
            continue
        cell_counts = [len(point.centres) for point in points]
        errors = [point.errors[0] for point in points]
        label = f"{scheme}, {reconstruction}"
        if len(points) > 1:
            # With deltaX = 1/N, error proportional to N**(-p) gives this p.
            # Use the actual cell-count ratio in case failed meshes were skipped.
            grid_order = math.log(errors[-2] / errors[-1]) / math.log(cell_counts[-1] / cell_counts[-2])
            label += f", order {grid_order:.3f}"
        grid_axis.loglog(cell_counts, errors, "o-", color=SPATIAL_COLORS[key],
                         label=label)

    # Mesh slope guides for first- and second-order decay. Limited vanLeer
    # need not attain order two over the tested meshes, especially at extrema.
    for reconstruction, order in (("upwind", 1), ("vanLeer", 2)):
        points = spatial[("SSPRK2", reconstruction)]
        cell_counts = [len(point.centres) for point in points]
        fine_cells = cell_counts[-3:]
        grid_axis.loglog(fine_cells,
                         [1.6 * points[-1].errors[0] * (cell_counts[-1] / n)**order for n in fine_cells],
                         "k:", alpha=0.55, label=rf"$O(N^{{-{order}}})$")

    time_axis.set(title=f"Timestep refinement on {NX} cells\nCoarsest CFL {cfl:g}", xlabel=r"Timestep $\Delta t$ ($\mu$s)",
                  ylabel="Density RMS error vs. discrete reference")
    grid_axis.set(title=f"Mesh refinement at CFL {cfl:g}", xlabel="Number of cells N",
                  ylabel="Density RMS error vs. analytical advection")
    # Timesteps remain in seconds internally; only tick labels use microseconds.
    time_ticks = sorted(point.delta_t for point, _ in temporal if point.scheme == "SSPRK2")
    time_axis.set_xticks(time_ticks, [f"{dt * 1e6:.3g}" for dt in time_ticks])
    grid_axis.set_xticks(cell_counts, [f"{n:,}" for n in cell_counts])
    for axis in (time_axis, grid_axis):
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.grid(which="major", alpha=0.22)
        axis.legend(frameon=False, loc="best", fontsize=8)

    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_studies(cfl):
    """Collect measurements from both studies at the requested CFL."""
    print(f"Running {CROSSINGS} domain crossings to t = {FINAL_TIME:g} s", flush=True)
    print(f"Timestep refinement on {NX} cells", flush=True)
    temporal = []
    # The helper runs legacy and all SSP-RK variants on the same upwind mesh.
    # No order is available for the first timestep of each integrator.
    for point, rates in time_study(cfl):
        order = f"{rates[0]:.3f}" if rates else "-"
        print(f"{point.scheme:8s} {point.steps:6d} steps   RMS {point.errors[0]:.6e}   "
              f"order {order}", flush=True)
        temporal.append((point, rates))
    spatial = {}
    failures = []
    # Each mesh run targets the same number of crossings. Refining N also
    # reduces deltaT to keep the prescribed advective CFL fixed.
    for scheme, reconstruction in SPATIAL_COLORS:
        print(f"Running {scheme}, {reconstruction} mesh refinement at CFL {cfl:g}", flush=True)
        points = []
        for point in grid_study(reconstruction, scheme, cfl):
            if isinstance(point, FailedMeasurement):
                # A negative-temperature abort is returned as a failed result
                # by the helper. Preserve its log and continue to finer meshes.
                # Other unexpected solver or validation errors still stop execution.
                print(f"{point.n_cells:4d} cells   FAILED at t={point.reached_time:g} s   "
                      f"{point.reason}", flush=True)
                failures.append(point)
                continue
            order = (f"{math.log(points[-1].errors[0] / point.errors[0]) / math.log(len(point.centres) / len(points[-1].centres)):.3f}"
                     if points else "-")
            print(f"{len(point.centres):4d} cells   RMS {point.errors[0]:.6e}   order {order}   "
                  f"amplitude {abs(point.density_mode):.6g}", flush=True)
            points.append(point)
        spatial[(scheme, reconstruction)] = points

    return temporal, spatial, failures


def write_results(temporal, spatial, failures, output, cfl):
    """Write gathered measurements without launching further solver runs.

    This also accepts measurements collected by separate verification workers.
    Each CFL has its own output directory so comparisons remain available.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for point in failures:
        name = f"failure_{point.scheme}_{point.reconstruction}_{point.n_cells}.log"
        (output / name).write_text(point.log)

    # RMS errors use fields normalized by mean density. Rates compare successive
    # runs; an empty rate marks the first result rather than an order of zero.
    with (output / "temporal_convergence.csv").open("w", newline="") as result:
        writer = csv.writer(result)
        writer.writerow(("scheme", "cells", "steps", "delta_t", "final_time", "crossings",
                         "rho_rms", "rho_order", "rho_Y_rms", "rho_Y_order", "cfl", "base_cfl"))
        for point, rates in temporal:
            density_order, tracer_order = rates if rates else ("", "")
            writer.writerow((point.scheme, len(point.centres), point.steps, point.delta_t,
                             FINAL_TIME, CROSSINGS, point.errors[0], density_order,
                             point.errors[1], tracer_order,
                             CROSSINGS * len(point.centres) / point.steps, cfl))

    with (output / "mesh_convergence.csv").open("w", newline="") as result:
        writer = csv.writer(result)
        writer.writerow(("scheme", "reconstruction", "cells", "steps", "delta_t", "final_time", "crossings", "rho_rms",
                         "rho_order", "rho_Y_rms", "rho_Y_order", "retained_density_amplitude",
                         "density_phase_error_rad", "status", "reached_time", "failure_reason", "cfl"))
        for (scheme, reconstruction), points in spatial.items():
            previous = None
            for point in points:
                rates = (tuple(math.log(old / new) / math.log(len(point.centres) / len(previous.centres))
                               for old, new in zip(previous.errors, point.errors)) if previous else ("", ""))
                # density_mode is the fundamental Fourier coefficient divided
                # by its initial value. Its magnitude is the retained amplitude.
                # Remove the exact advective phase to obtain phase error in radians.
                phase_error = cmath.phase(point.density_mode * cmath.exp(1j * math.tau * CROSSINGS))
                writer.writerow((scheme, reconstruction, len(point.centres), point.steps, point.delta_t,
                                 FINAL_TIME, CROSSINGS, point.errors[0], rates[0], point.errors[1], rates[1],
                                 abs(point.density_mode), phase_error, "completed", FINAL_TIME, "",
                                 CROSSINGS * len(point.centres) / point.steps))
                previous = point
        for point in failures:
            # final_time is the target; reached_time records the failing step.
            # Leave final-time errors blank because this run did not finish.
            writer.writerow((point.scheme, point.reconstruction, point.n_cells, point.steps,
                             point.delta_t, FINAL_TIME, CROSSINGS, "", "", "", "", "", "",
                             "failed", point.reached_time, point.reason,
                             CROSSINGS * point.n_cells / point.steps))

    needs_zoom = plot_profiles(spatial, output / "profiles.png", cfl)
    if needs_zoom:
        plot_profiles(spatial, output / "profiles_zoom.png", cfl, zoom=True)
    plot_convergence(temporal, spatial, output / "convergence.png", cfl)
    print(f"Plots written to {output}")


def main():
    """Run both studies and preserve results separately for each CFL."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfl", type=float, default=0.5,
                        help="mesh CFL and coarsest temporal CFL (default: 0.5)")
    args = parser.parse_args()
    temporal, spatial, failures = run_studies(args.cfl)
    # Keep default CFL results at the plots root and additional CFLs separate.
    output = ANALYSIS / "plots"
    if args.cfl != 0.5:
        output /= f"CFL_{args.cfl:g}"
    write_results(temporal, spatial, failures, output, args.cfl)


if __name__ == "__main__":
    main()
