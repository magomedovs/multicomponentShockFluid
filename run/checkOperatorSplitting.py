#!/usr/bin/env python3
"""Run the fixed-mesh SSP-RK and implicit transport regression with Foundation 14."""

import cmath
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


NX = 16
NTRANSVERSE = 2
NCELLS = NX * NTRANSVERSE**2
DELTA_T = 0.0001
TIME_NAME = "0.0001"
PRESSURE = 100000
TEMPERATURE = 300
MOLAR_MASS = 28
CP = 1040
MU = 1
PR = 0.71
PATCHES = (
    ("xMin", "xMax", "0 4 7 3"),
    ("xMax", "xMin", "1 2 6 5"),
    ("yMin", "yMax", "0 1 5 4"),
    ("yMax", "yMin", "3 7 6 2"),
    ("zMin", "zMax", "0 3 2 1"),
    ("zMax", "zMin", "4 5 6 7"),
)
MODE = [cmath.exp(1j * math.tau * (i + 0.5) / NX) for i in range(NX)] * NTRANSVERSE**2
INITIAL_UY = [1e-3 * value.imag for value in MODE]
INITIAL_Y = [0.4 + 0.1 * value.imag for value in MODE]


def foam_file(path, content, field_class="dictionary"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"FoamFile\n{{\n    format ascii;\n    class {field_class};\n"
        f"    object {path.name};\n}}\n\n{content}\n"
    )


def field(case, name, dimensions, internal, field_class="volScalarField"):
    boundary = "\n".join(f"    {patch} {{ type cyclic; }}" for patch, _, _ in PATCHES)
    foam_file(
        case / "0" / name,
        f"dimensions [{dimensions}];\ninternalField {internal};\n"
        f"boundaryField\n{{\n{boundary}\n}}",
        field_class,
    )


def nonuniform(kind, values):
    return f"nonuniform List<{kind}> {len(values)}\n(\n" + "\n".join(values) + "\n)"


def create_case(case, scheme, outer, velocity, viscosity, *,
                diffusion="Euler", diffusion_correctors=2):
    boundary = "\n".join(
        f"    {patch} {{ type cyclic; neighbourPatch {other}; faces (({face})); }}"
        for patch, other, face in PATCHES
    )
    foam_file(case / "system/blockMeshDict", f"""
vertices
(
    (0 0 0) (1 0 0) (1 1 0) (0 1 0)
    (0 0 1) (1 0 1) (1 1 1) (0 1 1)
);
blocks
(
    hex (0 1 2 3 4 5 6 7) ({NX} {NTRANSVERSE} {NTRANSVERSE}) simpleGrading (1 1 1)
);
boundary
(
{boundary}
);
""")
    foam_file(case / "system/controlDict", f"""
solver multicomponentShockFluid;
startFrom startTime;
startTime 0;
endTime {DELTA_T};
deltaT {DELTA_T};
adjustTimeStep no;
writeControl timeStep;
writeInterval 1;
writeFormat ascii;
writePrecision 16;
""")
    # Identical left/right reconstructions give a central advection operator.
    foam_file(case / "system/fvSchemes", f"""
fluxScheme Kurganov;
advectionTimeScheme {scheme};
diffusionTimeScheme {diffusion};
ddtSchemes {{ default Euler; }}
gradSchemes {{ default Gauss linear; }}
divSchemes {{ default none; }}
laplacianSchemes {{ default Gauss linear orthogonal; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default orthogonal; }}
""")
    foam_file(case / "system/fvSolution", f"""
solvers
{{
    rho {{ solver diagonal; }}
    "(U|e|Yi).*"
    {{
        solver PBiCGStab;
        preconditioner diagonal;
        tolerance 1e-12;
        relTol 0;
    }}
}}
PIMPLE
{{
    nOuterCorrectors {outer};
    diffusionCorrectors {diffusion_correctors};
}}
""")
    species_properties = f"""
{{
    specie {{ molWeight {MOLAR_MASS}; }}
    thermodynamics {{ Cp {CP}; hf 0; }}
    transport {{ mu {viscosity}; Pr {PR}; }}
}}
"""
    foam_file(case / "constant/physicalProperties", f"""
thermoType
{{
    type hePsiThermo;
    mixture multicomponentMixture;
    transport const;
    thermo hConst;
    energy sensibleInternalEnergy;
    equationOfState perfectGas;
    specie specie;
}}
species (inertA inertB);
defaultSpecie inertB;
inertA {species_properties}
inertB {species_properties}
""")
    foam_file(case / "constant/momentumTransport", "simulationType laminar;")
    foam_file(case / "constant/reactionProperties", "reactionModel none;")
    field(case, "p", "1 -1 -2 0 0 0 0", f"uniform {PRESSURE}")
    field(case, "T", "0 0 0 1 0 0 0", f"uniform {TEMPERATURE}")
    field(case, "U", "0 1 -1 0 0 0 0", nonuniform(
        "vector", [f"({ux:.17g} {uy:.17g} {uz:.17g})" for ux, uy, uz in velocity]
    ), "volVectorField")
    field(case, "inertA", "0 0 0 0 0 0 0", nonuniform(
        "scalar", [f"{value:.17g}" for value in INITIAL_Y]
    ))
    field(case, "inertB", "0 0 0 0 0 0 0", nonuniform(
        "scalar", [f"{1 - value:.17g}" for value in INITIAL_Y]
    ))


def run(case, command, *args):
    result = subprocess.run([command, "-case", str(case), *args], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        match = f"{command} failed for {case.name} with exit {result.returncode}"
        raise RuntimeError(f"{match}\n{result.stdout}")
    return result.stdout


def read_internal(path, n_cells=NCELLS):
    text = path.read_text().split("internalField", 1)[1].split(";", 1)[0].split()
    if text[0] == "uniform":
        values = " ".join(text[1:]).replace("(", " ").replace(")", " ").split()
        return [float(value) for value in values] * n_cells
    values = " ".join(text[3:]).replace("(", " ").replace(")", " ").split()
    count = int(text[2])
    assert count == n_cells, f"Unexpected size in {path}"
    return [float(value) for value in values]


def check_close(label, actual, expected, tolerance):
    assert len(actual) == len(expected), f"{label}, unexpected field size"
    assert all(math.isfinite(value) for value in actual), f"{label}, non-finite result"
    error = max(abs(a - b) for a, b in zip(actual, expected))
    assert error <= tolerance, f"{label}, max error {error:.6g}, tolerance {tolerance:g}"


def run_case(case, scheme, outer, velocity, viscosity):
    create_case(case, scheme, outer, velocity, viscosity)
    run(case, "blockMesh")
    log = run(case, "foamRun")
    assert len(re.findall(r"^Time = ", log, re.M)) == 1, log
    species_solves = len(re.findall(r"Solving for inertA,", log))
    assert species_solves == (4 if viscosity else 0), log
    if outer > 1:
        actual = re.findall(r"^PIMPLE: Iteration (\d+)", log, re.M)
        assert actual == [str(i + 1) for i in range(outer)], log

    return case / TIME_NAME


def check_diffusion(case, scheme, outer):
    # There is no flow across the x faces and no inviscid shear dissipation.
    result = run_case(case, scheme, outer, [(0, uy, 0) for uy in INITIAL_UY], MU)
    rho = read_internal(result / "rho")
    density = rho[0]
    assert density > 0, f"{case.name}, non-positive density"
    check_close("density uniformity", rho, [density] * NCELLS, 1e-10)
    velocity = read_internal(result / "U")
    uy = velocity[1::3]
    species = read_internal(result / "inertA")

    # Two backward-Euler half-steps attenuate a mode of the discrete Laplacian.
    # The small shear amplitude keeps viscous heating from driving appreciable
    # acoustic motion in the intervening advection step.
    laplacian_magnitude = 4 * (NX * math.sin(math.pi / NX)) ** 2
    viscosity = MU / density
    advance = 0.5 * DELTA_T * viscosity * laplacian_magnitude
    check_close("shear velocity", uy, [value / (1 + advance)**2 for value in INITIAL_UY], 1e-8)
    check_close("tracer mass fraction", species, [
        0.4 + (value - 0.4) / (1 + advance / PR)**2 for value in INITIAL_Y
    ], 1e-9)
    check_close("species closure", [
        a + b for a, b in zip(species, read_internal(result / "inertB"))
    ], [1.0] * NCELLS, 1e-12)

    # In a closed periodic domain the lost kinetic energy becomes internal energy.
    temperature = read_internal(result / "T")
    cv = CP - PRESSURE / (density * TEMPERATURE)
    change = sum(cv * (value - TEMPERATURE) for value in temperature)
    change += 0.5 * (sum(value**2 for value in velocity) - sum(value**2 for value in INITIAL_UY))
    assert abs(change / NCELLS) < 1e-8, f"{case.name}, energy change {change / NCELLS:.6g} J/kg"
    print(f"{scheme} diffusion, {outer} PIMPLE outer corrector(s): passed")
    return uy, species


def check_advection(case, scheme, nstages):
    ux = 200
    result = run_case(case, scheme, 3, [(ux, 0, 0)] * NCELLS, 0)
    z = -1j * DELTA_T * ux * NX * math.sin(math.tau / NX)
    amplification = 1 + z
    if nstages >= 2:
        amplification += z**2 / 2
    if nstages >= 3:
        amplification += z**3 / 6
    if nstages == 4:
        amplification += z**4 / 48
    expected = [0.4 + 0.1 * (value * amplification).imag for value in MODE]
    check_close("advected tracer", read_internal(result / "inertA"), expected, 1e-10)
    print(f"{scheme} advection with 3 PIMPLE outer correctors: passed")


def main():
    for command in ("blockMesh", "foamRun"):
        if shutil.which(command) is None:
            raise SystemExit(f"{command} is missing. Load OpenFOAM Foundation 14 first.")

    with tempfile.TemporaryDirectory(prefix="multicomponentShockFluid-") as temp_dir:
        directory = Path(temp_dir)
        for scheme, nstages in (("Euler", 1), ("SSPRK2", 2), ("SSPRK3", 3), ("SSPRK43", 4)):
            one_pass = check_diffusion(directory / f"{scheme}-1", scheme, 1)
            three_pass = check_diffusion(directory / f"{scheme}-3", scheme, 3)
            check_close("outer corrector velocity invariance", one_pass[0], three_pass[0], 1e-10)
            check_close("outer corrector tracer invariance", one_pass[1], three_pass[1], 1e-11)
            check_advection(directory / f"{scheme}-advection", scheme, nstages)


if __name__ == "__main__":
    main()
