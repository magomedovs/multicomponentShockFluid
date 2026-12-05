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

#include "multicomponentShockFluid.H"
#include "PstreamReduceOps.H"
#include "fvConstraints.H"
#include "fvModels.H"
#include "fvcSurfaceIntegrate.H"

#include <cmath>

namespace Foam
{
namespace
{

struct Stage
{
    scalar initialWeight;
    scalar stageWeight;
    scalar residualWeight;
};


struct ConservedState
{
    scalarField mass;
    vectorField momentum;
    scalarField energy;
    List<scalarField> species;

    ConservedState
    (
        const scalarField& volume,
        const volScalarField& rho,
        const volVectorField& U,
        const volScalarField& e,
        const PtrList<volScalarField>& Y
    )
    :
        mass(volume*rho.primitiveField()),
        momentum(mass*U.primitiveField()),
        energy(mass*(e.primitiveField() + 0.5*magSqr(U.primitiveField()))),
        species(Y.size())
    {
        forAll(Y, i)
        {
            species[i] = mass*Y[i].primitiveField();
        }
    }
};


template<class Type>
void updateAmount
(
    Field<Type>& amount,
    const Field<Type>& initialAmount,
    const SurfaceField<Type>& flux,
    const scalarField& meshVolume,
    const Stage& stage,
    const scalar dt
)
{
    amount =
        stage.initialWeight*initialAmount
      + stage.stageWeight*amount
      - dt*meshVolume*fvc::surfaceIntegrate(flux)().primitiveField();
}


template<class Type>
void addSource
(
    Field<Type>& amount,
    const tmp<fvMatrix<Type>>& source,
    const VolField<Type>& field,
    const scalarField& meshVolume,
    const scalar dt
)
{
    // The operator on the right of an equation contributes A*q - b.
    // Evaluate it at the stage input, including its implicit coefficients.
    // The model assembled its integrated source on the current mesh.
    amount += dt*meshVolume*(source & field)().primitiveField();
}


template<class Type>
void constrainStage
(
    const fvConstraints& constraints,
    VolField<Type>& field,
    const scalarField& coefficient,
    const dimensionSet& coefficientDimensions
)
{
    if (!constraints.constrainsField(field.name()))
    {
        return;
    }

    // Present the local explicit update as a diagonal equation. This also
    // supports constraints that act on a matrix, such as fixedValue.
    fvMatrix<Type> eqn(field, coefficientDimensions*field.dimensions());
    eqn.diag() = coefficient;
    eqn.source() = coefficient*field.primitiveField();

    constraints.constrain(eqn);
    if (eqn.diagonal())
    {
        dictionary controls;
        controls.add("solver", word("diagonal"));
        eqn.solve(controls);
    }
    else
    {
        eqn.solve();
    }
    constraints.constrain(field);
}


bool validMass(const scalarField& mass)
{
    for (const scalar value : mass)
    {
        if (!(value > 0) || !std::isfinite(value))
        {
            return false;
        }
    }
    return true;
}

} // End anonymous namespace
} // End namespace Foam


void Foam::solvers::multicomponentShockFluid::advanceAdvection
(
    const scalar dt,
    const scalar startFraction,
    const scalar endFraction
)
{
    // Shu–Osher coefficients for Qnext = a*Qinitial + b*Qstage + c*dt*L(Qstage).
    List<Stage> stages;
    const char* schemeName = "Euler";
    switch (advectionScheme_)
    {
        case AdvectionScheme::Euler:
            stages = {{0, 1, 1}};
            break;

        case AdvectionScheme::SSPRK2:
            schemeName = "SSPRK2";
            stages = {{0, 1, 1}, {0.5, 0.5, 0.5}};
            break;

        case AdvectionScheme::SSPRK3:
            schemeName = "SSPRK3";
            stages =
            {
                {0, 1, 1},
                {0.75, 0.25, 0.25},
                {1.0/3.0, 2.0/3.0, 2.0/3.0}
            };
            break;

        case AdvectionScheme::SSPRK43:
            schemeName = "SSPRK43";
            stages =
            {
                {0, 1, 0.5},
                {0, 1, 0.5},
                {2.0/3.0, 1.0/3.0, 1.0/6.0},
                {0, 1, 0.5}
            };
            break;
    }

    Info<< "Advancing advection (" << schemeName << ", " << fluxScheme_
        << ", stages = " << stages.size() << "), dt = " << dt << " s" << endl;

    volScalarField& e = thermo_.he();
    const Foam::fvModels& models = fvModels();
    const Foam::fvConstraints& constraints = fvConstraints();

    label closureSpecie = thermo_.defaultSpecie();
    if (closureSpecie < 0)
    {
        closureSpecie = Y_.size() - 1;
    }
    if
    (
        closureSpecie >= 0
     &&
        (
            constraints.constrainsField(Y_[closureSpecie].name())
         || models.addsSupToField(Y_[closureSpecie].name())
        )
    )
    {
        // Prefer a carrier whose balance is free of configured modifications.
        // Broad mass models can advertise every species, so keep an
        // unconstrained carrier as a fallback for these models.
        forAll(Y_, i)
        {
            const word& name = Y_[i].name();
            if (!constraints.constrainsField(name))
            {
                if (!models.addsSupToField(name))
                {
                    closureSpecie = i;
                    break;
                }
                if (constraints.constrainsField(Y_[closureSpecie].name()))
                {
                    closureSpecie = i;
                }
            }
        }
    }

    const scalarField& meshVolume = mesh.V().primitiveField();
    const scalarField volumeChange(meshVolume - stepStartVolumes_);
    const scalar fractionSpan = endFraction - startFraction;
    scalarField stageVolume(stepStartVolumes_ + startFraction*volumeChange);
    scalar stageTime = 0;

    const ConservedState initial(stageVolume, rho_, U_, e, Y_);
    ConservedState state(initial);
    forAll(stages, stagei)
    {
        const Stage& stage = stages[stagei];
        const scalar stageDt = stage.residualWeight*dt;
        const advectiveFlux::Fluxes flux(evaluateAdvectiveFlux());

        updateAmount
        (
            state.mass,
            initial.mass,
            flux.mass(),
            meshVolume,
            stage,
            stageDt
        );
        updateAmount
        (
            state.momentum,
            initial.momentum,
            flux.momentum(),
            meshVolume,
            stage,
            stageDt
        );
        updateAmount
        (
            state.energy,
            initial.energy,
            flux.totalEnergy(),
            meshVolume,
            stage,
            stageDt
        );

        if (models.addsSupToField(rho_.name()))
        {
            addSource(state.mass, models.source(rho_), rho_, meshVolume, stageDt);
        }
        if (models.addsSupToField(U_.name()))
        {
            addSource
            (
                state.momentum,
                models.source(rho_, U_),
                U_,
                meshVolume,
                stageDt
            );
        }
        if (models.addsSupToField(e.name()))
        {
            addSource
            (
                state.energy,
                models.source(rho_, e),
                e,
                meshVolume,
                stageDt
            );
        }

        forAll(Y_, i)
        {
            if (i == closureSpecie)
            {
                continue;
            }

            const volScalarField& Yi = Y_[i];
            updateAmount
            (
                state.species[i],
                initial.species[i],
                flux.species[i],
                meshVolume,
                stage,
                stageDt
            );
            if (models.addsSupToField(Yi.name()))
            {
                addSource
                (
                    state.species[i],
                    models.source(rho_, Yi),
                    Yi,
                    meshVolume,
                    stageDt
                );
            }
        }

        // The global swept-volume flux stays fixed throughout the step.
        // Apply the Shu–Osher coefficients to the volume change over this
        // advection interval, starting at its own physical time fraction.
        stageTime = stage.stageWeight*stageTime + stage.residualWeight;
        const scalar stageFraction = startFraction + stageTime*fractionSpan;
        stageVolume = stepStartVolumes_ + stageFraction*volumeChange;
        if
        (
            returnReduce
            (
                !validMass(state.mass) || !validMass(stageVolume),
                orOp<bool>()
            )
        )
        {
            FatalErrorInFunction
                << "Invalid mass or cell volume at advection stage "
                << stagei + 1 << ". Reduce the time step or use a more "
                << "limiting reconstruction." << exit(FatalError);
        }

        rho_.primitiveFieldRef() = state.mass/stageVolume;
        constrainStage(constraints, rho_, stageVolume/stageDt, dimVolume/dimTime);

        if (returnReduce(!validMass(rho_.primitiveField()), orOp<bool>()))
        {
            FatalErrorInFunction
                << "Invalid density at advection stage " << stagei + 1
                << exit(FatalError);
        }

        state.mass = stageVolume*rho_.primitiveField();
        const scalarField massRate(state.mass/stageDt);
        const dimensionSet massRateDimensions(dimMass/dimTime);

        U_.primitiveFieldRef() = state.momentum/state.mass;
        constrainStage(constraints, U_, massRate, massRateDimensions);

        forAll(Y_, i)
        {
            if (i != closureSpecie)
            {
                Y_[i].primitiveFieldRef() = state.species[i]/state.mass;
                constrainStage(constraints, Y_[i], massRate, massRateDimensions);
            }
        }
        if (closureSpecie >= 0)
        {
            // The carrier takes the remaining continuity balance, including
            // model sources. This keeps the sum of species masses equal to mass.
            scalarField& closure = Y_[closureSpecie].primitiveFieldRef();
            closure = scalar(1);
            forAll(Y_, i)
            {
                if (i != closureSpecie)
                {
                    closure -= Y_[i].primitiveField();
                }
            }
            constrainStage
            (
                constraints,
                Y_[closureSpecie],
                massRate,
                massRateDimensions
            );
        }

        e.primitiveFieldRef() =
            state.energy/state.mass - 0.5*magSqr(U_.primitiveField());
        constrainStage(constraints, e, massRate, massRateDimensions);

        bool invalidState = false;
        forAll(rho_, celli)
        {
            scalar sumY = 0;
            forAll(Y_, i)
            {
                const scalar Yi = Y_[i][celli];
                sumY += Yi;
                invalidState = invalidState || !(Yi >= -100*small);
            }
            if
            (
                invalidState
             || (!Y_.empty() && mag(sumY - 1) > 100*small)
             || !std::isfinite(e[celli])
             || !std::isfinite(magSqr(U_[celli]))
            )
            {
                invalidState = true;
                break;
            }
        }
        if (returnReduce(invalidState, orOp<bool>()))
        {
            FatalErrorInFunction
                << "Invalid energy, velocity, or composition at advection "
                << "stage " << stagei + 1 << ". Check source and constraint "
                << "compatibility or reduce the time step."
                << exit(FatalError);
        }

        refreshState();

        if
        (
            returnReduce
            (
                !validMass(thermo_.T().primitiveField())
             || !validMass(thermo_.psi().primitiveField()),
                orOp<bool>()
            )
        )
        {
            FatalErrorInFunction
                << "Invalid temperature or compressibility at advection stage "
                << stagei + 1 << exit(FatalError);
        }

        if (stagei + 1 < stages.size())
        {
            state = ConservedState(stageVolume, rho_, U_, e, Y_);
        }
    }
}

// ************************************************************************* //
