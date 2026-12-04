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
#include "fvcDiv.H"

#include <cmath>

void Foam::solvers::multicomponentShockFluid::advanceHyperbolic
(
    const scalar deltaT
)
{
    // Shu-Osher coefficients for Qnext = a*Qinitial + b*Qstage + c*dt*L(Qstage).
    struct Stage
    {
        scalar initialWeight;
        scalar stageWeight;
        scalar residualWeight;
    };

    List<Stage> stages;
    const char* schemeName = nullptr;
    switch (hyperbolicTimeScheme_)
    {
        case HyperbolicTimeScheme::SSPRK2:
            schemeName = "SSPRK2";
            stages = {{0, 1, 1}, {0.5, 0.5, 0.5}};
            break;

        case HyperbolicTimeScheme::SSPRK3:
            schemeName = "SSPRK3";
            stages =
            {
                {0, 1, 1},
                {0.75, 0.25, 0.25},
                {1.0/3.0, 2.0/3.0, 2.0/3.0}
            };
            break;

        case HyperbolicTimeScheme::SSPRK43:
            schemeName = "SSPRK43";
            stages =
            {
                {0, 1, 0.5},
                {0, 1, 0.5},
                {2.0/3.0, 1.0/3.0, 1.0/6.0},
                {0, 1, 0.5}
            };
            break;

        case HyperbolicTimeScheme::legacy:
            FatalErrorInFunction
                << "Expected an SSP Runge-Kutta scheme" << exit(FatalError);
            return;
    }

    Info<< "Hyperbolic time scheme: " << schemeName << " (" << stages.size()
        << " stages)" << endl;

    volScalarField& e = thermo_.he();
    const auto refreshState = [&](const label stage)
    {
        forAll(Y_, i)
        {
            Y_[i].correctBoundaryConditions();
        }
        U_.correctBoundaryConditions();
        e.correctBoundaryConditions();
        thermo_.correct();

        const scalarField& T = thermo_.T().primitiveField();
        const scalarField& psi = thermo_.psi().primitiveField();
        bool invalidThermo = false;
        forAll(T, celli)
        {
            if
            (
                !(T[celli] > 0) || !std::isfinite(T[celli])
             || !(psi[celli] > 0) || !std::isfinite(psi[celli])
            )
            {
                invalidThermo = true;
                break;
            }
        }
        if (returnReduce(invalidThermo, orOp<bool>()))
        {
            FatalErrorInFunction
                << "Invalid temperature or compressibility at SSP-RK stage "
                << stage << exit(FatalError);
        }

        pressureCorrector();
        K = 0.5*magSqr(U_);
    };
    refreshState(0);

    const scalarField rhoInitial(rho_.primitiveField());
    const vectorField rhoUInitial(rhoInitial*U_.primitiveField());
    const scalarField rhoEInitial
    (
        rhoInitial*(e.primitiveField() + K.primitiveField())
    );
    List<scalarField> rhoYInitial(Y_.size());
    forAll(Y_, i)
    {
        rhoYInitial[i] = rhoInitial*Y_[i].primitiveField();
    }

    scalarField stageRho(rhoInitial);
    vectorField stageRhoU(rhoUInitial);
    scalarField stageRhoE(rhoEInitial);
    List<scalarField> stageRhoY(rhoYInitial);

    const label defaultSpecie = thermo_.defaultSpecie();
    const label closureSpecie = defaultSpecie >= 0 ? defaultSpecie : Y_.size()-1;

    forAll(stages, stagei)
    {
        fluxPredictor();

        const Stage& stage = stages[stagei];
        const scalar a = stage.initialWeight;
        const scalar b = stage.stageWeight;
        const scalar dt = stage.residualWeight*deltaT;

        // The registered fields still describe the input state of this stage.
        stageRho =
            a*rhoInitial + b*stageRho - dt*fvc::div(phi_)().primitiveField();
        stageRhoU =
            a*rhoUInitial + b*stageRhoU
          - dt*fvc::div(momentumFlux())().primitiveField();
        stageRhoE =
            a*rhoEInitial + b*stageRhoE
          - dt*fvc::div(energyFlux())().primitiveField();

        // The remaining species carries the continuity flux minus the sum of
        // the independent species fluxes. Take the corresponding cell balance
        // as a remainder to keep sum(rhoYi) = rho to round-off.
        scalarField closureMass(stageRho);
        forAll(Y_, i)
        {
            if (i == closureSpecie)
            {
                continue;
            }

            stageRhoY[i] =
                a*rhoYInitial[i] + b*stageRhoY[i]
              - dt*fvc::div(speciesFlux(Y_[i]))().primitiveField();
            closureMass -= stageRhoY[i];
        }
        if (closureSpecie >= 0)
        {
            stageRhoY[closureSpecie].transfer(closureMass);
        }

        label invalidCell = -1;
        forAll(stageRho, celli)
        {
            const scalar rhoi = stageRho[celli];
            if
            (
                !(rhoi > 0) || !std::isfinite(rhoi)
             || !std::isfinite(magSqr(stageRhoU[celli]))
             || !std::isfinite(stageRhoE[celli])
            )
            {
                invalidCell = celli;
                break;
            }

            forAll(stageRhoY, i)
            {
                const scalar rhoYi = stageRhoY[i][celli];
                if (!std::isfinite(rhoYi) || rhoYi < -100*small*rhoi)
                {
                    invalidCell = celli;
                    break;
                }
            }
            if (invalidCell >= 0)
            {
                break;
            }
        }
        if (returnReduce(invalidCell >= 0, orOp<bool>()))
        {
            FatalErrorInFunction
                << "Invalid conservative state at SSP-RK stage " << stagei+1
                << ". Reduce the timestep or use a more limiting reconstruction."
                << exit(FatalError);
        }

        rho_.primitiveFieldRef() = stageRho;
        U_.primitiveFieldRef() = stageRhoU/stageRho;
        e.primitiveFieldRef() =
            stageRhoE/stageRho - 0.5*magSqr(U_.primitiveField());
        forAll(Y_, i)
        {
            Y_[i].primitiveFieldRef() = stageRhoY[i]/stageRho;
        }
        refreshState(stagei+1);
    }

    // Supply the transport models with fluxes from the post-advection state.
    fluxPredictor();
}

// ************************************************************************* //
