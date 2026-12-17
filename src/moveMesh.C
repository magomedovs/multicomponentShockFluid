/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2023 OpenFOAM Foundation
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

// * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * * //

void Foam::solvers::multicomponentShockFluid::moveMesh()
{
    if (pimple.firstIter())
    {
        // Move the mesh
        mesh_.move();
    }
}


void Foam::solvers::multicomponentShockFluid::motionCorrector()
{
    if (pimple.firstIter())
    {
        if (mesh.changing())
        {
            meshCourantNo();
            evaluateAdvectiveFlux();
        }
    }
}


void Foam::solvers::multicomponentShockFluid::updateMesh()
{
    if (!mesh.topoChanging() && !mesh.distributing())
    {
        mesh_.update();
        return;
    }

    const auto mapIO = [this](const word& name)
    {
        return IOobject
        (
            name,
            runTime.name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        );
    };

    // Register the remaining conserved densities so fvMesh maps them
    // alongside rho during topology changes and redistribution.
    volScalarField& e = thermo_.he();
    volVectorField rhoU(mapIO("mapRhoU"), rho_*U_);
    volScalarField rhoE(mapIO("mapRhoE"), rho_*(e + 0.5*magSqr(U_)));
    PtrList<volScalarField> rhoY(Y_.size());
    forAll(Y_, i)
    {
        rhoY.set
        (
            i,
            new volScalarField(mapIO("mapRhoY_" + Y_[i].name()), rho_*Y_[i])
        );
    }

    if (!mesh_.update())
    {
        return;
    }

    if (gMin(rho_.primitiveField()) <= 0)
    {
        FatalErrorInFunction
            << "Non-positive density after mesh update" << exit(FatalError);
    }

    // Restore the primitives in place, preserving their patch types and their
    // identity in the registry. The next time increment stores these fields as
    // the Euler old-time state on the new mesh.
    U_.primitiveFieldRef() = rhoU.primitiveField()/rho_.primitiveField();
    e.primitiveFieldRef() =
        rhoE.primitiveField()/rho_.primitiveField()
      - 0.5*magSqr(U_.primitiveField());
    forAll(Y_, i)
    {
        Y_[i].primitiveFieldRef() =
            rhoY[i].primitiveField()/rho_.primitiveField();
    }
    refreshState();
}
