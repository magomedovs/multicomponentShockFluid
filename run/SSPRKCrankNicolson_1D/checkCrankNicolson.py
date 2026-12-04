#!/usr/bin/env python3
"""Verify CN diffusion, Strang coupling, conservation and PIMPLE invariance.

Run with Foundation 14 and the rebuilt module loaded. Cases are temporary;
the numerical report is saved beside the existing convergence analysis.
From this case directory run ``python3 checkCrankNicolson.py``. The shared
case-generation helper is imported from ../checkOperatorSplitting.py.
"""

import cmath
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

CASE = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE.parent))

from checkOperatorSplitting import (
    CP, DELTA_T, INITIAL_Y, MODE, MOLAR_MASS, NCELLS, NX, PRESSURE,
    TEMPERATURE, check_close, create_case, field, nonuniform, read_internal, run,
)


SCHEMES = (("SSPRK2", 2), ("SSPRK3", 3), ("SSPRK43", 4))
R = 8314.46261815324 / MOLAR_MASS
CV = CP - R
RHO = PRESSURE / (R * TEMPERATURE)
MU = 100.0
OUTPUT = CASE.parent / "SSPRKConvergenceAnalysis_1D" / "CrankNicolson"


def configure(case, scheme, outer, *, ux=0, amplitude=1e-3):
    velocity = [(ux, amplitude * mode.imag, 0) for mode in MODE]
    create_case(case, scheme, outer, velocity, MU)
    path = case / "system/fvSchemes"
    path.write_text(path.read_text().replace(
        f"hyperbolicTimeScheme {scheme};",
        f"hyperbolicTimeScheme {scheme};\ndiffusionTimeScheme CrankNicolson;",
    ))


def solve(case, scheme, stages, steps=1):
    run(case, "blockMesh")
    log = run(case, "foamRun")
    (case / "log.foamRun").write_text(log)
    updates = re.findall(r"^Hyperbolic time scheme: (\w+) \((\d+) stages\)", log, re.M)
    assert updates == [(scheme, str(stages))] * (2 * steps), (case, len(updates))
    assert log.count("Diffusion time scheme: CrankNicolson (Strang splitting)") == steps
    assert len(re.findall(r"^Time = ", log, re.M)) == steps
    return case / f"{DELTA_T:g}"


def check_modes(case, scheme, stages, outer):
    configure(case, scheme, outer)
    result = solve(case, scheme, stages)
    rho = read_internal(result / "rho")
    density = math.fsum(rho) / NCELLS
    uy = read_internal(result / "U")[1::3]
    y = read_internal(result / "inertA")
    lap = 4 * (NX * math.sin(math.pi / NX))**2
    viscous = DELTA_T * MU / density * lap
    cn = lambda z: (1 - 0.5 * z) / (1 + 0.5 * z)
    check_close("CN shear", uy, [1e-3 * mode.imag * cn(viscous) for mode in MODE], 2e-10)
    check_close("CN species", y, [0.4 + (v - 0.4) * cn(viscous / .71) for v in INITIAL_Y], 2e-9)
    check_close("mass density", rho, [density] * NCELLS, 1e-8)
    check_close("species closure", [a + b for a, b in zip(y, read_internal(result / "inertB"))],
                [1] * NCELLS, 1e-12)
    print(f"{scheme}: CN shear/species, {outer} outer corrector(s) passed", flush=True)
    return uy, y, density


def check_energy(case):
    # A finite shear amplitude tests viscous work and kinetic/internal energy
    # exchange. Every RK stage and the CN diffusion solve must conserve total E.
    configure(case, "SSPRK3", 8, amplitude=10)
    result = solve(case, "SSPRK3", 3)
    rho = read_internal(result / "rho")
    u = read_internal(result / "U")
    temperature = read_internal(result / "T")
    final = math.fsum(r * (CV * t + .5 * sum(v*v for v in u[3*i:3*i+3]))
                      for i, (r, t) in enumerate(zip(rho, temperature))) / NCELLS
    initial = RHO * (CV * TEMPERATURE + .5 * math.fsum((10*m.imag)**2 for m in MODE) / NCELLS)
    change = final - initial
    assert abs(change) < 1e-6, change
    assert abs(math.fsum(rho) / NCELLS - RHO) < 1e-12
    print(f"CN total-energy conservation: {change:.3e} J/m^3", flush=True)
    return change


def thermal_reference():
    # Linearised compressible Navier-Stokes on the SAME central spatial grid.
    # This removes spatial error and tests noncommuting H/D operators, including
    # longitudinal stress, heat conduction and acoustic coupling. Gauss linear
    # uses D for gradients and L for the implicit Laplacian; the explicit stress
    # correction contributes D^2/3, rather than L/3 on this finite mesh.
    gamma = CP / CV
    sound = math.sqrt(gamma * R * TEMPERATURE)
    d = 1j * NX * math.sin(math.tau / NX)
    lap = -4 * (NX * math.sin(math.pi / NX))**2
    nu = MU / RHO
    matrix = np.array([
        [-200*d, -sound*d, 0],
        [-R*TEMPERATURE/sound*d, -200*d + nu*(lap + d*d/3), -R*TEMPERATURE/sound*d],
        [0, -(gamma-1)*sound*d, -200*d + gamma*nu/.71*lap],
    ], dtype=complex)
    values, vectors = np.linalg.eig(matrix)
    amplitude = vectors @ (np.exp(values*DELTA_T) * np.linalg.solve(vectors, [0, 0, 1e-6]))
    reference = tuple(np.array([(value * mode).real for mode in MODE]) for value in amplitude)
    return sound, reference


def check_convergence(root):
    sound, exact = thermal_reference()
    records = []
    for scheme, stages in SCHEMES:
        previous = None
        # Finer steps put the density error near the linearisation/roundoff
        # floor for this very small perturbation; use the resolved error range.
        for steps in (5, 10, 20, 40):
            case = root / f"thermal-{scheme}-{steps}"
            configure(case, scheme, 10, ux=200, amplitude=0)
            for name, value, dimensions in (
                ("T", TEMPERATURE, "0 0 0 1 0 0 0"),
                ("p", PRESSURE, "1 -1 -2 0 0 0 0"),
            ):
                field(case, name, dimensions, nonuniform("scalar", [
                    f"{value*(1+1e-6*mode.real):.17g}" for mode in MODE
                ]))
            path = case / "system/controlDict"
            path.write_text(path.read_text().replace(f"deltaT {DELTA_T};", f"deltaT {DELTA_T/steps:.16g};"))
            result = solve(case, scheme, stages, steps)
            observed = (
                np.array(read_internal(result / "rho")) / RHO - 1,
                (np.array(read_internal(result / "U"))[::3] - 200) / sound,
                np.array(read_internal(result / "T")) / TEMPERATURE - 1,
            )
            errors = tuple(float(np.sqrt(np.mean(((a-b)/1e-6)**2))) for a, b in zip(observed, exact))
            rates = tuple(math.log2(a/b) for a, b in zip(previous, errors)) if previous else ()
            records.append(dict(scheme=scheme, steps=steps, delta_t=DELTA_T/steps,
                                scaled_rms=dict(zip(("rho", "U", "T"), errors)),
                                orders=dict(zip(("rho", "U", "T"), rates))))
            print(f"{scheme}: thermal {steps} steps, RMS {errors}, orders {rates}", flush=True)
            previous = errors
        assert all(1.8 < order < 2.2 for order in rates), (scheme, rates)
    return records


def check_rejections(root):
    for label, scheme, replacement, expected in (
        ("legacy", "legacy", None, "requires an SSP-RK"),
        ("unknown", "SSPRK2", ("CrankNicolson;", "invalid;"), "Unknown diffusionTimeScheme"),
        ("physical-ddt", "SSPRK2", ("default Euler;", "default CrankNicolson 1;"), "requires the Euler ddt"),
    ):
        case = root / label
        configure(case, scheme, 1)
        if replacement:
            path = case / "system/fvSchemes"
            path.write_text(path.read_text().replace(*replacement))
        run(case, "blockMesh")
        try:
            run(case, "foamRun")
        except RuntimeError as error:
            assert expected in str(error), str(error)[-2000:]
        else:
            raise AssertionError(f"{label} configuration was accepted")
    print("Invalid scheme selections rejected", flush=True)


def check_restart(root):
    # CN's initial residual is per-step data, not physical old-time history.
    # Restarting after one step must match an uninterrupted two-step run.
    restarted, continuous = root / "restarted", root / "continuous"
    configure(restarted, "SSPRK3", 3, ux=200, amplitude=0)
    solve(restarted, "SSPRK3", 3)
    path = restarted / "system/controlDict"
    path.write_text(path.read_text().replace("startFrom startTime;", "startFrom latestTime;")
                    .replace(f"endTime {DELTA_T};", f"endTime {2*DELTA_T};"))
    run(restarted, "foamRun")
    configure(continuous, "SSPRK3", 3, ux=200, amplitude=0)
    path = continuous / "system/controlDict"
    path.write_text(path.read_text().replace(f"endTime {DELTA_T};", f"endTime {2*DELTA_T};"))
    solve(continuous, "SSPRK3", 3, steps=2)
    errors = {}
    for name in ("rho", "U", "p", "T", "inertA", "inertB"):
        a = read_internal(restarted / f"{2*DELTA_T:g}" / name)
        b = read_internal(continuous / f"{2*DELTA_T:g}" / name)
        check_close(f"restart {name}", a, b, 1e-8)
        errors[name] = max(abs(x-y) for x, y in zip(a, b))
    print(f"Restart equivalence: {errors}", flush=True)
    return errors


def main():
    global RHO, R, CV
    for command in ("blockMesh", "foamRun"):
        if shutil.which(command) is None:
            raise SystemExit("Load OpenFOAM Foundation 14 first.")
    with tempfile.TemporaryDirectory(prefix="multicomponentShockFluid-cn-") as temporary:
        root = Path(temporary)
        for scheme, stages in SCHEMES:
            one = check_modes(root / f"{scheme}-1", scheme, stages, 1)
            # Use this OpenFOAM build's gas constant, inferred from its uniform
            # reference density. Different constant databases differ slightly.
            RHO = one[2]
            R = PRESSURE / (RHO * TEMPERATURE)
            CV = CP - R
            four = check_modes(root / f"{scheme}-4", scheme, stages, 4)
            check_close("outer-invariant U", one[0], four[0], 2e-10)
            check_close("outer-invariant Y", one[1], four[1], 2e-9)
        energy_change = check_energy(root / "energy")
        records = check_convergence(root)
        check_rejections(root)
        restart = check_restart(root)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "verification.json").write_text(json.dumps(dict(
        diffusion="CrankNicolson", splitting="H(dt/2) D(dt) H(dt/2)",
        energy_change_J_per_m3=energy_change, thermal_convergence=records,
        restart_max_absolute_differences=restart,
    ), indent=2) + "\n")
    print(f"Verification saved to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
