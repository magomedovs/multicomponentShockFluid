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

Class
    Foam::solvers::multicomponentShockFluid

Description
    Solver module for density-based solution of compressible reacting flow

SourceFiles
    multicomponentShockFluid.C

See also
    Foam::solvers::basicFluidSolver

\*---------------------------------------------------------------------------*/

#ifndef multicomponentShockFluid_H
#define multicomponentShockFluid_H

#include "advectiveFlux.H"
#include "basicFluidSolver.H"
#include "compressibleMomentumTransportModel.H"
#include "fluidMulticomponentThermophysicalTransportModel.H"
#include "psiMulticomponentThermo.H"
#include "reactionModel.H"

namespace Foam
{
namespace solvers
{

class multicomponentShockFluid
:
    public basicFluidSolver
{
    autoPtr<psiMulticomponentThermo> thermoPtr_;
    psiMulticomponentThermo& thermo_;
    volScalarField& p_;
    volScalarField rho_;
    volVectorField U_;
    surfaceScalarField phi_;
    volScalarField K;
    const bool inviscid;
    autoPtr<compressible::momentumTransportModel> momentumTransport;
    PtrList<volScalarField>& Y_;
    autoPtr<reactionModel> reaction;
    autoPtr<fluidMulticomponentThermophysicalTransportModel>
        thermophysicalTransport;

    enum class AdvectionScheme
    {
        Euler,
        SSPRK2,
        SSPRK3,
        SSPRK43
    };

    autoPtr<advectiveFlux> flux_;
    word fluxScheme_;
    AdvectionScheme advectionScheme_;
    scalar diffusionTheta_;
    label diffusionCorrectors_;
    scalarField stepStartVolumes_;

    void readSplitControls();
    void updateMesh();
    void storeTimeHistory();
    void refreshState();
    void closeComposition();
    advectiveFlux::Fluxes evaluateAdvectiveFlux();
    void advanceAdvection
    (
        const scalar dt,
        const scalar startFraction,
        const scalar endFraction
    );
    void advanceDiffusion(const scalar dt);
    void advanceChemistry(const scalar dt, const label halfStep);

public:

    const psiMulticomponentThermo& thermo;
    const volScalarField& p;
    const volScalarField& rho;
    const volVectorField& U;
    const surfaceScalarField& phi;
    const PtrList<volScalarField>& Y;

    TypeName("multicomponentShockFluid");

    explicit multicomponentShockFluid(fvMesh& mesh);
    multicomponentShockFluid(const multicomponentShockFluid&) = delete;
    ~multicomponentShockFluid() override;

    void preSolve() override;
    void moveMesh() override;
    void motionCorrector() override;
    void prePredictor() override;
    void momentumTransportPredictor() override;
    void thermophysicalTransportPredictor() override;
    void momentumPredictor() override;
    void thermophysicalPredictor() override;
    void pressureCorrector() override;
    void momentumTransportCorrector() override;
    void thermophysicalTransportCorrector() override;
    void postSolve() override;

    void operator=(const multicomponentShockFluid&) = delete;
};

}
}

#endif

// ************************************************************************* //
