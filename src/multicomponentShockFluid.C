/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2023-2025 OpenFOAM Foundation
     \\/     M anipulation  | Copyright (C) 2025-2026 Shamil Magomedov
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#include "multicomponentShockFluid.H"
#include "addToRunTimeSelectionTable.H"
#include "linear.H"
#include "localEulerDdtScheme.H"
#include "maxwellSlipUFvPatchVectorField.H"

namespace Foam
{
namespace solvers
{
    defineTypeNameAndDebug(multicomponentShockFluid, 0);
    addToRunTimeSelectionTable(solver, multicomponentShockFluid, fvMesh);
}
}


Foam::solvers::multicomponentShockFluid::multicomponentShockFluid(fvMesh& mesh)
:
    basicFluidSolver(mesh),

    thermoPtr_(psiMulticomponentThermo::New(mesh)),

    thermo_(thermoPtr_()),

    p_(thermo_.p()),

    rho_
    (
        IOobject
        (
            "rho",
            runTime.name(),
            mesh,
            IOobject::READ_IF_PRESENT,
            IOobject::AUTO_WRITE
        ),
        thermo_.renameRho()
    ),

    U_
    (
        IOobject
        (
            "U",
            runTime.name(),
            mesh,
            IOobject::MUST_READ,
            IOobject::AUTO_WRITE
        ),
        mesh,
        dimensions::velocity
    ),

    phi_
    (
        IOobject
        (
            "phi",
            runTime.name(),
            mesh,
            IOobject::READ_IF_PRESENT,
            IOobject::AUTO_WRITE
        ),
        linearInterpolate(rho_*U_) & mesh.Sf()
    ),

    K("K", 0.5*magSqr(U_)),

    inviscid(gMax(thermo_.mu().primitiveField()) <= 0),

    momentumTransport
    (
        compressible::momentumTransportModel::New
        (
            rho_,
            U_,
            phi_,
            thermo_
        )
    ),

    Y_(thermo_.Y()),

    reaction(reactionModel::New(thermo_, momentumTransport())),

    thermophysicalTransport
    (
        fluidMulticomponentThermophysicalTransportModel::New
        (
            momentumTransport(),
            thermo_
        )
    ),

    advectionScheme_(AdvectionScheme::Euler),
    diffusionTheta_(1),
    diffusionCorrectors_(2),

    thermo(thermo_),
    p(p_),
    rho(rho_),
    U(U_),
    phi(phi_),
    Y(Y_)
{
    thermo.validate(type(), "e");
    momentumTransport->validate();
    if (!inviscid)
    {
        mesh.schemes().setFluxRequired(U.name());
    }

    readSplitControls();
    storeTimeHistory();
    correctCoNum(evaluateAdvectiveFlux().waveSpeed());
}


Foam::solvers::multicomponentShockFluid::~multicomponentShockFluid() = default;


void Foam::solvers::multicomponentShockFluid::readSplitControls()
{
    const fvSchemes& schemes = mesh.schemes();
    if (schemes.steady() || fv::localEulerDdt::enabled(mesh))
    {
        FatalIOErrorInFunction(schemes)
            << "multicomponentShockFluid requires global transient time stepping"
            << exit(FatalIOError);
    }

    const word fluxScheme(schemes.lookupOrDefault<word>("fluxScheme", "Kurganov"));
    if (!flux_.valid() || fluxScheme != fluxScheme_)
    {
        flux_ = advectiveFlux::New(fluxScheme);
        fluxScheme_ = fluxScheme;
    }

    const word advection
    (
        schemes.lookupOrDefault<word>("advectionTimeScheme", "Euler")
    );
    if (advection == "Euler")
    {
        advectionScheme_ = AdvectionScheme::Euler;
    }
    else if (advection == "SSPRK2")
    {
        advectionScheme_ = AdvectionScheme::SSPRK2;
    }
    else if (advection == "SSPRK3")
    {
        advectionScheme_ = AdvectionScheme::SSPRK3;
    }
    else if (advection == "SSPRK43")
    {
        advectionScheme_ = AdvectionScheme::SSPRK43;
    }
    else
    {
        FatalIOErrorInFunction(schemes)
            << "Unknown advectionTimeScheme " << advection
            << ". Valid schemes are Euler, SSPRK2, SSPRK3, and SSPRK43."
            << exit(FatalIOError);
    }

    const word diffusion
    (
        schemes.lookupOrDefault<word>("diffusionTimeScheme", "Euler")
    );
    if (diffusion == "Euler")
    {
        diffusionTheta_ = 1;
    }
    else if (diffusion == "CrankNicolson")
    {
        diffusionTheta_ = 0.5;
    }
    else
    {
        FatalIOErrorInFunction(schemes)
            << "Unknown diffusionTimeScheme " << diffusion
            << ". Valid schemes are Euler and CrankNicolson."
            << exit(FatalIOError);
    }

    diffusionCorrectors_ =
        pimple.dict().lookupOrDefault<label>("diffusionCorrectors", 2);
    if (diffusionCorrectors_ < 1)
    {
        FatalIOErrorInFunction(pimple.dict())
            << "diffusionCorrectors must be at least one" << exit(FatalIOError);
    }
}


void Foam::solvers::multicomponentShockFluid::storeTimeHistory()
{
    rho_.oldTime();
    U_.oldTime();
    thermo_.he().oldTime();
    thermo_.T().oldTime();
    p_.oldTime();
    K.oldTime();
    phi_.oldTime();
    forAll(Y_, i)
    {
        Y_[i].oldTime();
    }
}


void Foam::solvers::multicomponentShockFluid::refreshState()
{
    forAll(Y_, i)
    {
        Y_[i].correctBoundaryConditions();
    }
    // Maxwell slip uses the stress correction when it updates its coefficients.
    tmp<fvVectorMatrix> stress;
    if
    (
        !inviscid
     && !mesh.foundObject<surfaceVectorField>
        (
            IOobject::groupName("devTauCorrFlux", U_.group())
        )
    )
    {
        for (const fvPatchVectorField& patch : U_.boundaryField())
        {
            if (isA<maxwellSlipUFvPatchVectorField>(patch))
            {
                stress = momentumTransport->divDevTau(U_);
                break;
            }
        }
    }

    U_.correctBoundaryConditions();
    thermo_.he().correctBoundaryConditions();
    K = 0.5*magSqr(U_);
    thermo_.correct();
    pressureCorrector();
}


Foam::solvers::advectiveFlux::Fluxes
Foam::solvers::multicomponentShockFluid::evaluateAdvectiveFlux()
{
    const volScalarField c
    (
        "c",
        sqrt(thermo_.Cp()/(thermo_.Cv()*thermo_.psi()))
    );
    auto fluxes = flux_->evaluate(rho_, U_, p_, thermo_.he(), c, Y_);
    phi_ = fluxes.mass();
    return fluxes;
}


void Foam::solvers::multicomponentShockFluid::preSolve()
{
    readSplitControls();
    fvModels().preUpdateMesh();
    updateMesh();
    stepStartVolumes_ = mesh.V().primitiveField();
    correctCoNum(evaluateAdvectiveFlux().waveSpeed());
}


void Foam::solvers::multicomponentShockFluid::prePredictor()
{
    if (pimple.flow() != pimple.thermophysics())
    {
        FatalIOErrorInFunction(pimple.dict())
            << "The split conservative advance requires flow and thermophysics "
            << "to be enabled together." << exit(FatalIOError);
    }

    if (pimple.firstIter())
    {
        storeTimeHistory();
    }
}


void Foam::solvers::multicomponentShockFluid::momentumTransportPredictor()
{
    if (!inviscid)
    {
        momentumTransport->predict();
    }
}


void Foam::solvers::multicomponentShockFluid::thermophysicalTransportPredictor()
{
    if (!inviscid)
    {
        thermophysicalTransport->predict();
    }
}


void Foam::solvers::multicomponentShockFluid::momentumPredictor()
{
    if (!pimple.firstIter())
    {
        return;
    }

    const scalar dt = runTime.deltaTValue();
    const scalar halfDt = 0.5*dt;

    advanceChemistry(halfDt, 1);
    if (inviscid)
    {
        advanceAdvection(dt, 0, 1);
    }
    else
    {
        advanceAdvection(halfDt, 0, 0.5);
        evaluateAdvectiveFlux();
        advanceDiffusion(dt);
        advanceAdvection(halfDt, 0.5, 1);
    }
    advanceChemistry(halfDt, 2);

    evaluateAdvectiveFlux();
}


void Foam::solvers::multicomponentShockFluid::thermophysicalPredictor()
{
    // Momentum, species and energy share the same conservative advance.
}


void Foam::solvers::multicomponentShockFluid::momentumTransportCorrector()
{
    if (!inviscid)
    {
        momentumTransport->correct();
    }
}


void Foam::solvers::multicomponentShockFluid::thermophysicalTransportCorrector()
{
    if (!inviscid)
    {
        thermophysicalTransport->correct();
    }
}


void Foam::solvers::multicomponentShockFluid::postSolve()
{}

// ************************************************************************* //
