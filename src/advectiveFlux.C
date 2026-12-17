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

#include "advectiveFlux.H"
#include "addToRunTimeSelectionTable.H"
#include "surfaceInterpolate.H"

#include <cmath>

namespace Foam
{
namespace solvers
{

defineTypeNameAndDebug(advectiveFlux, 0);
defineRunTimeSelectionTable(advectiveFlux, null);

namespace
{

template<class Type>
tmp<SurfaceField<Type>> reconstruct
(
    const VolField<Type>& vf,
    const surfaceScalarField& direction,
    const word& schemeName
)
{
    return fvc::interpolate
    (
        vf,
        direction,
        "reconstruct(" + schemeName + ')'
    );
}


template<class Type>
const Field<Type>& values(const SurfaceField<Type>& field, const label patchi)
{
    if (patchi < 0)
    {
        return field.primitiveField();
    }
    return field.boundaryField()[patchi];
}


template<class Type>
Field<Type>& valuesRef(SurfaceField<Type>& field, const label patchi)
{
    if (patchi < 0)
    {
        return field.primitiveFieldRef();
    }
    return field.boundaryFieldRef()[patchi];
}


struct ReconstructedState
{
    const surfaceScalarField rho;
    const surfaceVectorField rhoU;
    const surfaceScalarField pByRho;
    const surfaceScalarField e;
    const surfaceScalarField c;

    ReconstructedState
    (
        const volScalarField& density,
        const volVectorField& momentum,
        const volScalarField& pressureOverDensity,
        const volScalarField& energy,
        const volScalarField& soundSpeed,
        const word& energyScheme,
        const surfaceScalarField& direction
    )
    :
        rho(reconstruct(density, direction, density.name())),
        rhoU(reconstruct(momentum, direction, "U")),
        pByRho(reconstruct(pressureOverDensity, direction, "T")),
        e(reconstruct(energy, direction, energyScheme)),
        c(reconstruct(soundSpeed, direction, "T"))
    {}
};


struct StateValues
{
    const scalarField& rho;
    const vectorField& rhoU;
    const scalarField& pByRho;
    const scalarField& e;
    const scalarField& c;
    const label patch;

    StateValues(const ReconstructedState& state, const label patchi)
    :
        rho(values(state.rho, patchi)),
        rhoU(values(state.rhoU, patchi)),
        pByRho(values(state.pByRho, patchi)),
        e(values(state.e, patchi)),
        c(values(state.c, patchi)),
        patch(patchi)
    {}

    advectiveFlux::FaceState operator[](const label facei) const
    {
        const scalar density = rho[facei];
        const scalar pressureOverDensity = pByRho[facei];
        const scalar soundSpeed = c[facei];

        if
        (
            !(density > 0) || !std::isfinite(density)
         || !(pressureOverDensity > 0) || !std::isfinite(pressureOverDensity)
         || !(soundSpeed > 0) || !std::isfinite(soundSpeed)
        )
        {
            FatalErrorInFunction
                << "Invalid reconstructed density, p/rho or sound speed on "
                << "face " << facei << " with patch index " << patch
                << ". Check the state and reconstruction schemes."
                << exit(FatalError);
        }

        const vector velocity = rhoU[facei]/density;
        const scalar energy = e[facei] + 0.5*magSqr(velocity);
        if (!std::isfinite(energy))
        {
            FatalErrorInFunction
                << "Invalid reconstructed velocity or energy on face "
                << facei << " with patch index " << patch << exit(FatalError);
        }

        return
        {
            density, velocity, density*pressureOverDensity, energy, soundSpeed
        };
    }
};


struct SignalSpeeds
{
    const scalar uLeft;
    const scalar uRight;
    const scalar left;
    const scalar right;
    const scalar bound;

    SignalSpeeds
    (
        const advectiveFlux::FaceState& l,
        const advectiveFlux::FaceState& r,
        const vector& normal,
        const scalar meshSpeed
    )
    :
        uLeft((l.U & normal) - meshSpeed),
        uRight((r.U & normal) - meshSpeed),
        left(min(uLeft - l.c, uRight - r.c)),
        right(max(uLeft + l.c, uRight + r.c)),
        bound(max(mag(left), mag(right)))
    {}
};


advectiveFlux::FaceFlux centralFlux
(
    const advectiveFlux::FaceState& left,
    const advectiveFlux::FaceState& right,
    const vector& normal,
    const scalar meshSpeed,
    const SignalSpeeds& waves,
    const scalar leftWeight,
    const scalar dissipation
)
{
    const scalar rightWeight = 1 - leftWeight;
    const scalar massLeft = (leftWeight*waves.uLeft + dissipation)*left.rho;
    const scalar massRight = (rightWeight*waves.uRight - dissipation)*right.rho;
    const scalar pressure = leftWeight*left.p + rightWeight*right.p;

    return
    {
        massLeft,
        massRight,
        massLeft*left.U + massRight*right.U + pressure*normal,
        massLeft*left.E + massRight*right.E
      + leftWeight*left.p*(waves.uLeft + meshSpeed)
      + rightWeight*right.p*(waves.uRight + meshSpeed),
        waves.bound
    };
}


advectiveFlux::FaceFlux kurganovFlux
(
    const advectiveFlux::FaceState& left,
    const advectiveFlux::FaceState& right,
    const vector& normal,
    const scalar meshSpeed,
    const SignalSpeeds& waves
)
{
    const scalar positiveSpeed = max(waves.right, scalar(0));
    const scalar negativeSpeed = min(waves.left, scalar(0));
    const scalar spread = positiveSpeed - negativeSpeed;
    const scalar leftWeight = spread > vSmall ? positiveSpeed/spread : 0.5;

    return centralFlux
    (
        left, right, normal, meshSpeed, waves, leftWeight,
        -negativeSpeed*leftWeight
    );
}


class Kurganov : public advectiveFlux
{
public:

    TypeName("Kurganov");

    FaceFlux faceFlux
    (
        const FaceState& left,
        const FaceState& right,
        const vector& normal,
        const scalar meshSpeed
    ) const override
    {
        const SignalSpeeds waves(left, right, normal, meshSpeed);
        return kurganovFlux(left, right, normal, meshSpeed, waves);
    }
};


class Tadmor : public advectiveFlux
{
public:

    TypeName("Tadmor");

    FaceFlux faceFlux
    (
        const FaceState& left,
        const FaceState& right,
        const vector& normal,
        const scalar meshSpeed
    ) const override
    {
        const SignalSpeeds waves(left, right, normal, meshSpeed);

        return centralFlux
        (
            left, right, normal, meshSpeed, waves, 0.5, 0.5*waves.bound
        );
    }
};


class HLLC : public advectiveFlux
{
public:

    TypeName("HLLC");

    FaceFlux faceFlux
    (
        const FaceState& left,
        const FaceState& right,
        const vector& normal,
        const scalar meshSpeed
    ) const override
    {
        const SignalSpeeds waves(left, right, normal, meshSpeed);
        if (waves.left >= 0)
        {
            const scalar mass = left.rho*waves.uLeft;
            return
            {
                mass,
                0,
                mass*left.U + left.p*normal,
                mass*left.E + left.p*(waves.uLeft + meshSpeed),
                waves.bound
            };
        }
        if (waves.right <= 0)
        {
            const scalar mass = right.rho*waves.uRight;
            return
            {
                0,
                mass,
                mass*right.U + right.p*normal,
                mass*right.E + right.p*(waves.uRight + meshSpeed),
                waves.bound
            };
        }

        const scalar impedanceLeft = left.rho*(waves.left - waves.uLeft);
        const scalar impedanceRight = right.rho*(waves.right - waves.uRight);
        const scalar denominator = impedanceLeft - impedanceRight;
        if (mag(denominator) <= vSmall)
        {
            return kurganovFlux(left, right, normal, meshSpeed, waves);
        }

        const scalar contact =
            (right.p - left.p + impedanceLeft*waves.uLeft
          - impedanceRight*waves.uRight)/denominator;
        const scalar pressure =
            0.5
           *(
                left.p + impedanceLeft*(contact - waves.uLeft)
              + right.p + impedanceRight*(contact - waves.uRight)
            );

        if
        (
            !(waves.left < contact && contact < waves.right)
         || !(pressure > 0) || !std::isfinite(pressure)
        )
        {
            return kurganovFlux(left, right, normal, meshSpeed, waves);
        }

        const bool fromLeft = contact >= 0;
        const FaceState& state = fromLeft ? left : right;
        const scalar wave = fromLeft ? waves.left : waves.right;
        const scalar u = fromLeft ? waves.uLeft : waves.uRight;
        const scalar width = wave - contact;

        if (mag(width) <= small*waves.bound)
        {
            return kurganovFlux(left, right, normal, meshSpeed, waves);
        }

        // Rankine–Hugoniot jump conditions in the moving face frame.
        // Energy transport is relative; pressure work uses lab velocity.
        const scalar rhoStar = state.rho*((wave - u)/width);
        const vector velocityStar = state.U + (contact - u)*normal;
        const scalar energyStar =
            (
                (wave - u)*state.rho*state.E
              + pressure*(contact + meshSpeed) - state.p*(u + meshSpeed)
            )/width;

        if (!(rhoStar > 0) || !std::isfinite(energyStar))
        {
            return kurganovFlux(left, right, normal, meshSpeed, waves);
        }

        const scalar mass = rhoStar*contact;
        return
        {
            fromLeft ? mass : 0,
            fromLeft ? 0 : mass,
            mass*velocityStar + pressure*normal,
            energyStar*contact + pressure*(contact + meshSpeed),
            waves.bound
        };
    }
};

} // End anonymous namespace

defineTypeNameAndDebug(Kurganov, 0);
addToRunTimeSelectionTable(advectiveFlux, Kurganov, null);
defineTypeNameAndDebug(Tadmor, 0);
addToRunTimeSelectionTable(advectiveFlux, Tadmor, null);
defineTypeNameAndDebug(HLLC, 0);
addToRunTimeSelectionTable(advectiveFlux, HLLC, null);


autoPtr<advectiveFlux> advectiveFlux::New(const word& scheme)
{
    const auto constructor = nullConstructorTablePtr_->find(scheme);
    if (constructor == nullConstructorTablePtr_->end())
    {
        FatalErrorInFunction
            << "Unknown fluxScheme " << scheme << nl
            << "Valid flux schemes are " << nullConstructorTablePtr_->sortedToc()
            << exit(FatalError);
    }
    return constructor()();
}


advectiveFlux::Fluxes advectiveFlux::evaluate
(
    const volScalarField& rho,
    const volVectorField& U,
    const volScalarField& p,
    const volScalarField& e,
    const volScalarField& c,
    const PtrList<volScalarField>& Y
) const
{
    const fvMesh& mesh = rho.mesh();
    const surfaceScalarField positive
    (
        surfaceScalarField::New("pos", mesh, dimensionedScalar(dimless, 1))
    );
    const surfaceScalarField negative
    (
        surfaceScalarField::New("neg", mesh, dimensionedScalar(dimless, -1))
    );

    const volVectorField rhoU(rho*U);
    const volScalarField pByRho(p/rho);
    const fvSchemes& schemes = mesh.schemes();
    const word energyScheme
    (
        schemes.found("interpolationSchemes")
     && schemes.subDict("interpolationSchemes").found("reconstruct(e)")
      ? "e"
      : "T"
    );

    const ReconstructedState left
    (
        rho, rhoU, pByRho, e, c, energyScheme, positive
    );
    const ReconstructedState right
    (
        rho, rhoU, pByRho, e, c, energyScheme, negative
    );

    const dimensionedScalar zeroMassFlux(dimMass/dimTime, 0);
    surfaceScalarField massLeft
    (
        surfaceScalarField::New("massLeft", mesh, zeroMassFlux)
    );
    surfaceScalarField massRight
    (
        surfaceScalarField::New("massRight", mesh, zeroMassFlux)
    );

    Fluxes result;
    result.momentum = surfaceVectorField::New
    (
        "phiU",
        mesh,
        dimensionedVector(dimMass*dimVelocity/dimTime, vector::zero)
    );
    result.totalEnergy = surfaceScalarField::New
    (
        "phiE",
        mesh,
        dimensionedScalar(dimMass*sqr(dimVelocity)/dimTime, 0)
    );
    result.waveSpeed = surfaceScalarField::New
    (
        "acousticFlux",
        mesh,
        dimensionedScalar(dimVolume/dimTime, 0)
    );

    const surfaceScalarField* meshPhi = mesh.moving() ? &mesh.phi() : nullptr;

    // Evaluate the internal faces and each boundary patch in its local frame.
    // Directional interpolation supplies the remote state on coupled patches.
    for (label patchi = -1; patchi < mesh.boundary().size(); ++patchi)
    {
        const StateValues leftValues(left, patchi);
        const StateValues rightValues(right, patchi);
        const vectorField& Sf = values(mesh.Sf(), patchi);
        const scalarField& magSf = values(mesh.magSf(), patchi);
        const scalarField* meshFlux = meshPhi ? &values(*meshPhi, patchi) : nullptr;

        scalarField& leftOut = valuesRef(massLeft, patchi);
        scalarField& rightOut = valuesRef(massRight, patchi);
        vectorField& momentum = valuesRef(result.momentum.ref(), patchi);
        scalarField& energy = valuesRef(result.totalEnergy.ref(), patchi);
        scalarField& acoustic = valuesRef(result.waveSpeed.ref(), patchi);

        forAll(Sf, facei)
        {
            const scalar area = magSf[facei];
            const vector normal = Sf[facei]/area;
            const scalar meshSpeed = meshFlux ? (*meshFlux)[facei]/area : 0;
            const FaceFlux f = faceFlux
            (
                leftValues[facei], rightValues[facei], normal, meshSpeed
            );

            leftOut[facei] = area*f.massLeft;
            rightOut[facei] = area*f.massRight;
            momentum[facei] = area*f.momentum;
            energy[facei] = area*f.totalEnergy;
            acoustic[facei] = area*f.waveSpeed;
        }
    }

    result.mass = surfaceScalarField::New("massFlux", massLeft + massRight);

    result.species.setSize(Y.size());
    forAll(Y, i)
    {
        result.species.set
        (
            i,
            surfaceScalarField::New
            (
                "phi" + Y[i].name(),
                cmptMultiply(massLeft, reconstruct(Y[i], positive, "Yi"))
              + cmptMultiply(massRight, reconstruct(Y[i], negative, "Yi"))
            ).ptr()
        );
    }

    return result;
}

} // End namespace solvers
} // End namespace Foam

// ************************************************************************* //
