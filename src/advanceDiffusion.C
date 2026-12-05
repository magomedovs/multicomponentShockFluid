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
#include "fvcDiv.H"
#include "linear.H"

void Foam::solvers::multicomponentShockFluid::advanceDiffusion
(
    const scalar dt
)
{
    const scalar theta = diffusionTheta_;
    Info<< "Advancing diffusion (" << (theta == 1 ? "Euler" : "CrankNicolson")
        << ", Strang full step), dt = " << dt << " s" << endl;

    volScalarField& e = thermo_.he();
    const scalarField& meshVolumes = mesh.V().primitiveField();
    // Both advection halves use the midpoint volumes at the diffusion
    // interface. Spatial matrices still use the frozen face geometry.
    const scalarField storage
    (
        rho_.primitiveField()*(0.5*(stepStartVolumes_ + meshVolumes)/dt)
    );
    const vectorField startU(U_.primitiveField());
    const scalarField startE(e.primitiveField() + 0.5*magSqr(startU));

    List<scalarField> startY(Y_.size());
    forAll(Y_, i)
    {
        if (thermo_.solveSpecie(i))
        {
            startY[i] = Y_[i].primitiveField();
        }
    }

    const auto stressWork = [&](const fvVectorMatrix& stress)
    {
        return fvc::div(stress.flux() & linearInterpolate(U_));
    };

    const scalar oldWeight = 1 - theta;
    vectorField startMomentumResidual;
    List<scalarField> startSpeciesResidual(Y_.size());
    scalarField startEnergyResidual;

    // Models such as Fickian and MaxwellStefan cache their transport
    // coefficients on prediction. Use the state after the first advection half.
    thermophysicalTransport->predict();

    if (oldWeight > 0)
    {
        // Matrix action includes the coupled patch terms once. Save its
        // negative, cell-integrated value before solving for any new field.
        const fvVectorMatrix stress(momentumTransport->divDevTau(U_));
        startMomentumResidual = -meshVolumes*(stress & U_)().primitiveField();

        forAll(Y_, i)
        {
            if (thermo_.solveSpecie(i))
            {
                const fvScalarMatrix diffusion
                (
                    thermophysicalTransport->divj(Y_[i])
                );
                startSpeciesResidual[i] =
                    -meshVolumes*(diffusion & Y_[i])().primitiveField();
            }
        }

        const fvScalarMatrix heat(thermophysicalTransport->divq(e));
        startEnergyResidual =
            -meshVolumes
           *((heat & e)().primitiveField() + stressWork(stress)().primitiveField());
    }

    for (label corrector = 0; corrector < diffusionCorrectors_; ++corrector)
    {
        if (corrector > 0)
        {
            thermophysicalTransport->predict();
        }

        // Assemble stress first so Maxwell-slip patches can use its explicit
        // correction. Retain the unweighted matrix for the viscous work flux.
        const fvVectorMatrix stress(momentumTransport->divDevTau(U_));
        fvVectorMatrix UEqn(theta*stress);
        UEqn.diag() += storage;
        UEqn.source() += storage*startU;
        if (oldWeight > 0)
        {
            UEqn.source() += oldWeight*startMomentumResidual;
        }

        fvConstraints().constrain(UEqn);
        UEqn.solve();
        fvConstraints().constrain(U_);

        forAll(Y_, i)
        {
            if (thermo_.solveSpecie(i))
            {
                volScalarField& Yi = Y_[i];
                fvScalarMatrix YiEqn(theta*thermophysicalTransport->divj(Yi));
                YiEqn.diag() += storage;
                YiEqn.source() += storage*startY[i];
                if (oldWeight > 0)
                {
                    YiEqn.source() += oldWeight*startSpeciesResidual[i];
                }

                fvConstraints().constrain(YiEqn);
                YiEqn.solve("Yi");
                fvConstraints().constrain(Yi);
            }
        }
        closeComposition();

        // Solve for e with the new kinetic energy on the left of the
        // total-energy balance and the diffusion input on the right.
        fvScalarMatrix EEqn(theta*thermophysicalTransport->divq(e));
        EEqn.diag() += storage;
        EEqn.source() +=
            storage*(startE - 0.5*magSqr(U_.primitiveField()))
          - theta*meshVolumes*stressWork(stress)().primitiveField();
        if (oldWeight > 0)
        {
            EEqn.source() += oldWeight*startEnergyResidual;
        }

        fvConstraints().constrain(EEqn);
        EEqn.solve();
        fvConstraints().constrain(e);

        refreshState();
    }
}

// ************************************************************************* //
