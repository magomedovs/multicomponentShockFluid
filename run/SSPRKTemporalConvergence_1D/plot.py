#!/usr/bin/env python3
"""Run the benchmark sweeps and plot the final profiles and convergence."""

import cmath
import csv
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

CASE = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE.parent))
from checkSSPRKConvergence import CROSSINGS, FINAL_TIME, NX, analytical_profiles, grid_study, time_study


COLORS = {"SSPRK2": "#0072B2", "SSPRK3": "#D55E00", "SSPRK43": "#009E73"}
SPATIAL_COLORS = {"upwind": "#0072B2", "vanLeer": "#D55E00"}


def plot_profiles(spatial, output):
    x = [index / 512 for index in range(513)]
    continuous = analytical_profiles(x)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(f"Periodic wave after {CROSSINGS} crossings, t = {FINAL_TIME:g} s")

    for field, (axis, label) in enumerate(zip(axes, (r"$\rho/\bar\rho$", r"$\rho Y_A/\bar\rho$"))):
        axis.plot(x, continuous[field], color="#222222", label="Analytical advection")
        for reconstruction, points in spatial.items():
            fine = points[-1]
            axis.plot(fine.centres, fine.profiles[field], color=SPATIAL_COLORS[reconstruction],
                      ls="--", label=f"{reconstruction}, {len(fine.centres):,} cells")
        axis.set(xlabel="Position x (m)", ylabel=label, xlim=(0, 1))
        axis.grid(alpha=0.25)

    axes[0].legend(frameon=False, loc="best", fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_convergence(temporal, spatial, output):
    fig, (time_axis, grid_axis) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

    for scheme, color in COLORS.items():
        points = [(point, rates) for point, rates in temporal if point.scheme == scheme]
        time_axis.loglog([point.delta_t for point, _ in points],
                         [point.errors[0] for point, _ in points], "o-", color=color,
                         label=f"{scheme}, order {points[-1][1][0]:.3f}")

    coarse, fine = temporal[0][0], temporal[-1][0]
    for order, scale in ((2, 1.8), (3, 0.006)):
        time_steps = (fine.delta_t, coarse.delta_t)
        time_axis.loglog(time_steps, [scale * coarse.errors[0] * (dt / coarse.delta_t)**order
                                     for dt in time_steps], "k:", alpha=0.55,
                         label=rf"$O(\Delta t^{order})$")

    for reconstruction, points in spatial.items():
        cell_counts = [len(point.centres) for point in points]
        errors = [point.errors[0] for point in points]
        grid_order = math.log2(errors[-2] / errors[-1])
        grid_axis.loglog(cell_counts, errors, "o-", color=SPATIAL_COLORS[reconstruction],
                         label=f"{reconstruction}, order {grid_order:.3f}")
        order = 1 if reconstruction == "upwind" else 2
        fine_cells = cell_counts[-3:]
        grid_axis.loglog(fine_cells,
                         [1.6 * errors[-1] * (cell_counts[-1] / n)**order for n in fine_cells],
                         "k:", alpha=0.55, label=rf"$O(N^{{-{order}}})$")

    time_axis.set(title=f"Timestep refinement on {NX} cells", xlabel=r"Timestep $\Delta t$ ($\mu$s)",
                  ylabel="Density RMS error vs. discrete reference")
    grid_axis.set(title="SSPRK2 mesh refinement at CFL 0.5", xlabel="Number of cells N",
                  ylabel="Density RMS error vs. analytical advection")
    time_ticks = sorted(point.delta_t for point, _ in temporal if point.scheme == "SSPRK2")
    time_axis.set_xticks(time_ticks, [f"{dt * 1e6:.3g}" for dt in time_ticks])
    grid_axis.set_xticks(cell_counts, [f"{n:,}" for n in cell_counts])
    for axis in (time_axis, grid_axis):
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.grid(which="major", alpha=0.22)
        axis.legend(frameon=False, loc="best", fontsize=8)

    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    print(f"Running {CROSSINGS} domain crossings to t = {FINAL_TIME:g} s", flush=True)
    print(f"Timestep refinement on {NX} cells", flush=True)
    temporal = []
    for point, rates in time_study():
        order = f"{rates[0]:.3f}" if rates else "-"
        print(f"{point.scheme:8s} {point.steps:6d} steps   RMS {point.errors[0]:.6e}   "
              f"order {order}", flush=True)
        temporal.append((point, rates))
    spatial = {}
    for reconstruction in SPATIAL_COLORS:
        print(f"Running {reconstruction} mesh refinement at CFL 0.5", flush=True)
        points = []
        for point in grid_study(reconstruction):
            order = f"{math.log2(points[-1].errors[0] / point.errors[0]):.3f}" if points else "-"
            print(f"{len(point.centres):4d} cells   RMS {point.errors[0]:.6e}   order {order}   "
                  f"amplitude {abs(point.density_mode):.6g}", flush=True)
            points.append(point)
        spatial[reconstruction] = points

    output = CASE / "postProcessing/plots"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "temporal_convergence.csv").open("w", newline="") as result:
        writer = csv.writer(result)
        writer.writerow(("scheme", "cells", "steps", "delta_t", "final_time", "crossings",
                         "rho_rms", "rho_order", "rho_Y_rms", "rho_Y_order"))
        for point, rates in temporal:
            density_order, tracer_order = rates if rates else ("", "")
            writer.writerow((point.scheme, len(point.centres), point.steps, point.delta_t,
                             FINAL_TIME, CROSSINGS, point.errors[0], density_order,
                             point.errors[1], tracer_order))

    with (output / "mesh_convergence.csv").open("w", newline="") as result:
        writer = csv.writer(result)
        writer.writerow(("reconstruction", "cells", "steps", "delta_t", "final_time", "crossings", "rho_rms",
                         "rho_order", "rho_Y_rms", "rho_Y_order", "retained_density_amplitude",
                         "density_phase_error_rad"))
        for reconstruction, points in spatial.items():
            previous = None
            for point in points:
                rates = tuple(math.log2(old / new) for old, new in zip(previous, point.errors)) if previous else ("", "")
                phase_error = cmath.phase(point.density_mode * cmath.exp(1j * math.tau * CROSSINGS))
                writer.writerow((reconstruction, len(point.centres), point.steps, point.delta_t,
                                 FINAL_TIME, CROSSINGS, point.errors[0], rates[0], point.errors[1], rates[1],
                                 abs(point.density_mode), phase_error))
                previous = point.errors

    plot_profiles(spatial, output / "profiles.png")
    plot_convergence(temporal, spatial, output / "convergence.png")
    print(f"Plots written to {output}")


if __name__ == "__main__":
    main()
