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
#include "fvMeshStitcher.H"
#include "localEulerDdtScheme.H"
#include "fvcDdt.H"
#include "hydrostaticInitialisation.H"
#include "fvcMeshPhi.H"
#include "fvcVolumeIntegrate.H"
#include "fvcReconstruct.H"
#include "fvcSnGrad.H"
#include "addToRunTimeSelectionTable.H"

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

namespace Foam
{
namespace solvers
{
    defineTypeNameAndDebug(multicomponentShockFluid, 0);
    addToRunTimeSelectionTable(solver, multicomponentShockFluid, fvMesh);
}
}


// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //

Foam::solvers::multicomponentShockFluid::HyperbolicTimeScheme
Foam::solvers::multicomponentShockFluid::readHyperbolicTimeScheme
(
    const fvMesh& mesh
)
{
    const word scheme
    (
        mesh.schemes().lookupOrDefault<word>("hyperbolicTimeScheme", "legacy")
    );

    if (scheme == "legacy")
    {
        return HyperbolicTimeScheme::legacy;
    }
    if (scheme == "SSPRK2")
    {
        return HyperbolicTimeScheme::SSPRK2;
    }
    if (scheme == "SSPRK3")
    {
        return HyperbolicTimeScheme::SSPRK3;
    }
    if (scheme == "SSPRK43")
    {
        return HyperbolicTimeScheme::SSPRK43;
    }

    FatalIOErrorInFunction(mesh.schemes())
        << "Unknown hyperbolicTimeScheme " << scheme << nl
        << "Valid values are legacy, SSPRK2, SSPRK3 and SSPRK43"
        << exit(FatalIOError);

    return HyperbolicTimeScheme::legacy;
}


bool Foam::solvers::multicomponentShockFluid::splitEnabled() const
{
    return hyperbolicTimeScheme_ != HyperbolicTimeScheme::legacy;
}


Foam::solvers::multicomponentShockFluid::DiffusionTimeScheme
Foam::solvers::multicomponentShockFluid::readDiffusionTimeScheme
(
    const fvMesh& mesh
)
{
    const word scheme
    (
        mesh.schemes().lookupOrDefault<word>("diffusionTimeScheme", "Euler")
    );

    if (scheme == "Euler")
    {
        return DiffusionTimeScheme::Euler;
    }
    if (scheme == "CrankNicolson")
    {
        return DiffusionTimeScheme::CrankNicolson;
    }

    FatalIOErrorInFunction(mesh.schemes())
        << "Unknown diffusionTimeScheme " << scheme << nl
        << "Valid values are Euler and CrankNicolson" << exit(FatalIOError);
    return DiffusionTimeScheme::Euler;
}


bool Foam::solvers::multicomponentShockFluid::crankNicolson() const
{
    return diffusionTimeScheme_ == DiffusionTimeScheme::CrankNicolson;
}


Foam::scalar Foam::solvers::multicomponentShockFluid::diffusionWeight() const
{
    return crankNicolson() ? 0.5 : 1;
}


void Foam::solvers::multicomponentShockFluid::validateSplitConfiguration() const
{
    if
    (
        !transient() || LTS || mesh.dynamic() || mesh.moving()
     || mesh.stitcher().stitches()
    )
    {
        FatalErrorInFunction
            << "SSP-RK requires a stationary mesh and global transient time "
            << "stepping" << exit(FatalError);
    }

    if (!pimple.flow() || !pimple.thermophysics())
    {
        FatalErrorInFunction
            << "SSP-RK requires both flow and thermophysics to be enabled"
            << exit(FatalError);
    }

    if
    (
        fvModels().addsSupToField(rho.name())
     || fvConstraints().constrainsField(rho.name())
    )
    {
        FatalErrorInFunction
            << "SSP-RK holds density fixed during implicit transport and "
            << "requires a case without density sources or constraints"
            << exit(FatalError);
    }

    const auto requireEuler = [this](const word& fieldName)
    {
        const word key("ddt(" + rho.name() + ',' + fieldName + ')');
        Istream& scheme = mesh.schemes().ddt(key);
        const word name(scheme);

        if (name != "Euler")
        {
            FatalIOErrorInFunction(scheme)
                << "SSP-RK requires the Euler ddt scheme for " << key << nl
                << "Select time-centred split diffusion with the separate "
                << "diffusionTimeScheme CrankNicolson entry"
                << exit(FatalIOError);
        }
    };

    requireEuler(U.name());
    requireEuler(thermo.he().name());
    requireEuler(K.name());
    forAll(Y, i)
    {
        requireEuler(Y[i].name());
    }
}


void Foam::solvers::multicomponentShockFluid::correctCoNum(const surfaceScalarField& amaxSf)
{
    const scalarField sumAmaxSf(fvc::surfaceSum(amaxSf)().primitiveField());

    CoNum_ =
        0.5*gMax(sumAmaxSf/mesh.V().primitiveField())*runTime.deltaTValue();

    const scalar meanCoNum =
        0.5
       *(gSum(sumAmaxSf)/gSum(mesh.V().primitiveField()))
       *runTime.deltaTValue();

    Info<< "Courant Number mean: " << meanCoNum
        << " max: " << CoNum << endl;
}


// * * * * * * * * * * * * * Protected Member Functions  * * * * * * * * * * //

void Foam::solvers::multicomponentShockFluid::clearTemporaryFields()
{
    rho_pos.clear();
    rho_neg.clear();

    rhoU_pos.clear();
    rhoU_neg.clear();

    U_pos.clear();
    U_neg.clear();

    p_pos.clear();
    p_neg.clear();

    a_pos.clear();
    a_neg.clear();

    aSf.clear();

    aphiv_pos.clear();
    aphiv_neg.clear();

    devTau.clear();
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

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
        thermo_.renameRho() // thermo_.rho() thermo_.p()*thermo_.psi() thermo_.renameRho()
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
    
    inviscid
    (
        gMax(thermo_.mu().primitiveField()) > 0
        ? false
        : true
    ),
    
    momentumTransport
    (
//        inviscid
//        ? autoPtr<compressibleMomentumTransportModel>(nullptr)
//        : compressible::momentumTransportModel::New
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
//        inviscid
//      ? autoPtr<fluidMulticomponentThermophysicalTransportModel>(nullptr)
//      : fluidMulticomponentThermophysicalTransportModel::New
        fluidMulticomponentThermophysicalTransportModel::New
        (
            momentumTransport(),
            thermo_
        )
    ),

    fluxScheme
    (
        mesh.schemes().lookupOrDefault<word>("fluxScheme", "Kurganov")
    ),

    hyperbolicTimeScheme_(readHyperbolicTimeScheme(mesh)),

    diffusionTimeScheme_(readDiffusionTimeScheme(mesh)),

    thermo(thermo_),
    p(p_),
    rho(rho_),
    U(U_),
    phi(phi_),
    Y(Y_)
{
    
    //inviscid = true; 
    
    thermo.validate(type(), "e");

    if (crankNicolson() && !splitEnabled())
    {
        FatalIOErrorInFunction(mesh.schemes())
            << "diffusionTimeScheme CrankNicolson requires an SSP-RK "
            << "hyperbolicTimeScheme" << exit(FatalIOError);
    }

    if (splitEnabled())
    {
        validateSplitConfiguration();
    }

    if (momentumTransport.valid())
    {
        momentumTransport->validate();
        mesh.schemes().setFluxRequired(U.name());
    }

    fluxPredictor();

    if (transient())
    {
        const surfaceScalarField amaxSf
        (
            max(mag(aphiv_pos()), mag(aphiv_neg()))
        );

        correctCoNum(amaxSf);
    }
    else if (LTS)
    {
        Info<< "Using LTS" << endl;

        trDeltaT = tmp<volScalarField>
        (
            new volScalarField
            (
                IOobject
                (
                    fv::localEulerDdt::rDeltaTName,
                    runTime.name(),
                    mesh,
                    IOobject::READ_IF_PRESENT,
                    IOobject::AUTO_WRITE
                ),
                mesh,
                dimensionedScalar(dimless/dimTime, 1),
                extrapolatedCalculatedFvPatchScalarField::typeName
            )
        );
    }
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

Foam::solvers::multicomponentShockFluid::~multicomponentShockFluid()
{}


// * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * * //

void Foam::solvers::multicomponentShockFluid::preSolve()
{
    if (splitEnabled())
    {
        validateSplitConfiguration();
    }

    {
        const surfaceScalarField amaxSf
        (
            max(mag(aphiv_pos()), mag(aphiv_neg()))
        );

        if (transient())
        {
            correctCoNum(amaxSf);
        }
        else if (LTS)
        {
            setRDeltaT(amaxSf);
        }
    }

    fvModels().preUpdateMesh();

    if (mesh.topoChanging() || mesh.stitcher().stitches())
    {
        pos.clear();
        neg.clear();

        clearTemporaryFields();
    }

    // Update the mesh for topology change, mesh to mesh mapping
    mesh_.update();
}


void Foam::solvers::multicomponentShockFluid::prePredictor()
{
    if (splitEnabled())
    {
        if (pimple.firstIter())
        {
            // Preserve physical time history before changing the current fields.
            rho_.oldTime();
            U_.oldTime();
            thermo_.he().oldTime();
            K.oldTime();
            p_.oldTime();
            thermo_.T().oldTime();
            forAll(Y_, i)
            {
                Y_[i].oldTime();
            }

            advanceSplitChemistry();
            // CN uses H(dt/2) D(dt) H(dt/2), a symmetric Strang split.
            // Chemistry retains its existing integration ahead of this split.
            advanceHyperbolic
            (
                (crankNicolson() ? 0.5 : 1)*runTime.deltaTValue()
            );
            diffusionStartCached_ = false;

            // Cancel the physical old-time terms in the implicit equations.
            splitDdtU_ = fvc::ddt(rho_, U_);
            splitDdtE_ = fvc::ddt(rho_, thermo_.he());
            splitDdtK_ = fvc::ddt(rho_, K);
            splitDdtY_.setSize(Y_.size());
            forAll(Y_, i)
            {
                splitDdtY_.set(i, fvc::ddt(rho_, Y_[i]).ptr());
            }
        }
        return;
    }

    fluxPredictor();
    correctDensity();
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
{
    if (splitEnabled())
    {
        if (crankNicolson())
        {
            // Every outer pass has solved the same CN step. Apply the second
            // hyperbolic half-step only after the outer loop has finished.
            advanceHyperbolic(0.5*runTime.deltaTValue());
        }
        // Use the completed state for the next acoustic Courant number.
        fluxPredictor();
        splitDdtU_.clear();
        splitDdtY_.clear();
        splitDdtE_.clear();
        splitDdtK_.clear();
        diffusionStartU_.clear();
        diffusionStartY_.clear();
        diffusionStartE_.clear();
    }
}


// ************************************************************************* //
