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
#include "fvcDdt.H"
#include "linear.H"

// * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * * //

void Foam::solvers::multicomponentShockFluid::closeSplitComposition()
{
    const label defaultSpecie = thermo_.defaultSpecie();
    if (defaultSpecie < 0)
    {
        return;
    }

    volScalarField& defaultY = Y_[defaultSpecie];
    scalarField& defaultFraction = defaultY.primitiveFieldRef();
    defaultFraction = 1;

    forAll(Y_, i)
    {
        volScalarField& Yi = Y_[i];
        if (thermo_.solveSpecie(i))
        {
            Yi.max(scalar(0));
        }
        if (i != defaultSpecie)
        {
            defaultFraction -= Yi.primitiveField();
        }
    }

    defaultY.max(scalar(0));
    defaultY.correctBoundaryConditions();
}


void Foam::solvers::multicomponentShockFluid::advanceSplitChemistry()
{
    if (reaction->type() == "none")
    {
        return;
    }

    // Integrated chemistry starts from the physical old-time fields.
    reaction->correct();
    const tmp<volScalarField> heatRelease = reaction->Qdot();

    forAll(Y_, i)
    {
        if (thermo_.solveSpecie(i))
        {
            volScalarField& Yi = Y_[i];
            fvScalarMatrix YiEqn(fvm::ddt(rho, Yi) == reaction->R(Yi));
            YiEqn.solve("Yi");
        }
    }

    closeSplitComposition();

    volScalarField& e = thermo_.he();
    fvScalarMatrix EEqn(fvm::ddt(rho, e) == heatRelease);
    EEqn.solve();

    thermo_.correct();
    pressureCorrector();
}


void Foam::solvers::multicomponentShockFluid::thermophysicalPredictor()
{
    const bool split = splitEnabled();
    const scalar theta = diffusionWeight();
    if (!split)
    {
        reaction->correct();
    }

    forAll(Y, i)
    {
        volScalarField& Yi = Y_[i];

        if (thermo_.solveSpecie(i))
        {
            fvScalarMatrix YiEqn
            (
                fvm::ddt(rho, Yi) == theta*fvModels().source(rho, Yi)
            );

            if (split)
            {
                YiEqn -= splitDdtY_[i].internalField();
            }
            else
            {
                YiEqn += fvc::div(speciesFlux(Yi));
                YiEqn -= reaction->R(Yi);
            }

            if (!inviscid)
            {
                YiEqn += theta*thermophysicalTransport->divj(Yi);
            }

            if (crankNicolson())
            {
                YiEqn += (1 - theta)*diffusionStartY_[i].internalField();
            }

            YiEqn.relax();

            fvConstraints().constrain(YiEqn);

            YiEqn.solve("Yi");

            fvConstraints().constrain(Yi);
        }
        else
        {
            Yi.correctBoundaryConditions();
        }
    }

    if (split)
    {
        closeSplitComposition();
    }
    else
    {
        thermo_.normaliseY();
    }


    volScalarField& e = thermo_.he();

    fvScalarMatrix EEqn
    (
        fvm::ddt(rho, e) + fvc::ddt(rho, K)
     ==
        theta*fvModels().source(rho, e)
    );

    if (split)
    {
        // The kinetic and internal energy terms share the same reference.
        EEqn -= splitDdtE_().internalField();
        EEqn -= splitDdtK_().internalField();
    }
    else
    {
        EEqn += fvc::div(energyFlux());
        EEqn -= reaction->Qdot();
    }

    if (!inviscid)
    {
        const surfaceVectorField UFace
        (
            split
          ? linearInterpolate(U)
          : a_pos()*U_pos() + a_neg()*U_neg()
        );
        const surfaceScalarField devTauDotU
        (
            "devTauDotU",
            devTau() & UFace
        );

        EEqn += theta
           *(thermophysicalTransport->divq(e) + fvc::div(devTauDotU));
    }

    if (crankNicolson())
    {
        EEqn += (1 - theta)*diffusionStartE_().internalField();
    }

    EEqn.relax();

    fvConstraints().constrain(EEqn);

    EEqn.solve();

    fvConstraints().constrain(e);

    thermo_.correct();
}


// ************************************************************************* //
