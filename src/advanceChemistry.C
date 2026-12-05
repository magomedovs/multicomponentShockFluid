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
#include "fvConstraints.H"

void Foam::solvers::multicomponentShockFluid::closeComposition()
{
    const label closure = thermo_.defaultSpecie();
    if (closure < 0)
    {
        return;
    }

    scalarField& remainder = Y_[closure].primitiveFieldRef();
    remainder = 1;
    forAll(Y_, i)
    {
        if (i != closure)
        {
            scalarField& Yi = Y_[i].primitiveFieldRef();
            if (thermo_.solveSpecie(i))
            {
                Yi = max(Yi, scalar(0));
            }
            remainder -= Yi;
        }
    }
    remainder = max(remainder, scalar(0));
}


void Foam::solvers::multicomponentShockFluid::advanceChemistry
(
    const scalar dt
)
{
    if (reaction->type() == "none")
    {
        return;
    }

    // Integrated reaction models use physical old-time fields and cache
    // rates by time index. Assemble all rates at the start of this step.
    reaction->correct();
    const scalarField storage
    (
        rho_.primitiveField()*mesh.V().primitiveField()/dt
    );

    volScalarField& e = thermo_.he();
    fvScalarMatrix EEqn(e, dimEnergy/dimTime);
    EEqn.diag() = storage;
    EEqn.source() = storage*e.primitiveField();
    EEqn -= reaction->Qdot();

    PtrList<fvScalarMatrix> speciesEqns(Y_.size());
    forAll(Y_, i)
    {
        if (thermo_.solveSpecie(i))
        {
            volScalarField& Yi = Y_[i];
            speciesEqns.set(i, new fvScalarMatrix(Yi, dimMass/dimTime));
            fvScalarMatrix& YiEqn = speciesEqns[i];
            YiEqn.diag() = storage;
            YiEqn.source() = storage*Yi.primitiveField();
            YiEqn -= reaction->R(Yi);
        }
    }

    forAll(Y_, i)
    {
        if (speciesEqns.set(i))
        {
            fvScalarMatrix& YiEqn = speciesEqns[i];
            fvConstraints().constrain(YiEqn);
            YiEqn.solve("Yi");
            fvConstraints().constrain(Y_[i]);
        }
    }
    closeComposition();

    fvConstraints().constrain(EEqn);
    EEqn.solve();
    fvConstraints().constrain(e);

    refreshState();
}

// ************************************************************************* //
