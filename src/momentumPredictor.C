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
#include "fvmDdt.H"
#include "fvcDiv.H"

// * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * * //

void Foam::solvers::multicomponentShockFluid::momentumPredictor()
{
    volVectorField& U(U_);

    if (crankNicolson() && !diffusionStartCached_)
    {
        // Transport predictors have run, but U, e and Y still describe the
        // fixed input to diffusion. Cache every old residual before solving U.
        cacheDiffusionStart();
    }

    const scalar theta = diffusionWeight();

    // Construct the divDevTau matrix first
    // so that the maxwellSlipU BC can access the explicit part
    tmp<fvVectorMatrix> divDevTau;
    if (!inviscid)
    {
        divDevTau = momentumTransport->divDevTau(U);
    }

    fvVectorMatrix UEqn
    (
        fvm::ddt(rho, U)
      ==
        theta*fvModels().source(rho, U)
    );

    if (splitEnabled())
    {
        // Reference the same post-advection state on every outer corrector.
        UEqn -= splitDdtU_().internalField();
    }
    else
    {
        UEqn += fvc::div(momentumFlux());
    }

    if (!inviscid)
    {
        UEqn += theta*divDevTau();
    }

    if (crankNicolson())
    {
        UEqn += (1 - theta)*diffusionStartU_().internalField();
    }

    UEqn.relax();

    fvConstraints().constrain(UEqn);

    solve(UEqn);

    fvConstraints().constrain(U);
    K = 0.5*magSqr(U);

    if (!inviscid)
    {
        devTau = divDevTau->flux();
    }
}


// ************************************************************************* //
