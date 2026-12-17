/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2023 OpenFOAM Foundation
     \\/     M anipulation  | Copyright (C) 2026 Shamil Magomedov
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

#ifndef advectiveFlux_H
#define advectiveFlux_H

#include "fvMesh.H"
#include "surfaceFields.H"
#include "volFields.H"
#include "runTimeSelectionTables.H"

namespace Foam
{
namespace solvers
{

//- Numerical flux of the multicomponent Euler equations.
class advectiveFlux
{
public:

    // Face kernels work per unit area with an outward normal pointing left
    // to right. Velocity and total specific energy are in the lab frame.
    struct FaceState
    {
        scalar rho;
        vector U;
        scalar p;
        scalar E;
        scalar c;
    };

    // Species flux = massLeft*YiLeft + massRight*YiRight. waveSpeed is
    // the maximum absolute signal speed in the face frame.
    struct FaceFlux
    {
        scalar massLeft;
        scalar massRight;
        vector momentum;
        scalar totalEnergy;
        scalar waveSpeed;
    };

    // Area-integrated fluxes on the mesh with the owner-outward sign.
    struct Fluxes
    {
        tmp<surfaceScalarField> mass;
        tmp<surfaceScalarField> totalEnergy;
        tmp<surfaceScalarField> waveSpeed;
        tmp<surfaceVectorField> momentum;
        PtrList<surfaceScalarField> species;
    };

    TypeName("advectiveFlux");

    declareRunTimeSelectionTable(autoPtr, advectiveFlux, null, (), ());

    static autoPtr<advectiveFlux> New(const word& scheme);

    virtual ~advectiveFlux() = default;

    Fluxes evaluate
    (
        const volScalarField& rho,
        const volVectorField& U,
        const volScalarField& p,
        const volScalarField& e,
        const volScalarField& c,
        const PtrList<volScalarField>& Y
    ) const;

protected:

    virtual FaceFlux faceFlux
    (
        const FaceState& left,
        const FaceState& right,
        const vector& normal,
        const scalar meshSpeed
    ) const = 0;
};

} // End namespace solvers
} // End namespace Foam

#endif

// ************************************************************************* //
