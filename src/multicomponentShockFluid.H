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

#include "basicFluidSolver.H"
#include "compressibleMomentumTransportModel.H"

#include "psiMulticomponentThermo.H"
#include "reactionModel.H"
#include "fluidMulticomponentThermophysicalTransportModel.H"


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace solvers
{

/*---------------------------------------------------------------------------*\
                          Class multicomponentShockFluid Declaration
\*---------------------------------------------------------------------------*/

class multicomponentShockFluid
:
    public basicFluidSolver
{

protected:

    // Thermophysical properties

        //- Pointer to the fluid thermophysical properties
        autoPtr<psiMulticomponentThermo> thermoPtr_;

        //- Reference to the fluid thermophysical properties
        psiMulticomponentThermo& thermo_;

        //- Reference to the pressure field
        volScalarField& p_;

        //- The continuity density field
        volScalarField rho_;


    // Kinematic properties

        //- Velocity field
        volVectorField U_;

        //- Mass-flux field
        surfaceScalarField phi_;

        //- Kinetic energy field
        //  Used in the energy equation
        volScalarField K;

        
        // Momentum transport
        
        bool inviscid;
        
        //- Pointer to the momentum transport model
        autoPtr<compressible::momentumTransportModel> momentumTransport;
        

    // Composition

        PtrList<volScalarField>& Y_;


    // Reactions

        autoPtr<reactionModel> reaction;

        
    // Thermophysical transport

        autoPtr<fluidMulticomponentThermophysicalTransportModel>
            thermophysicalTransport;


    // Controls

        word fluxScheme;


    // Cached temporary fields

        tmp<surfaceScalarField> pos;
        tmp<surfaceScalarField> neg;

        tmp<surfaceScalarField> rho_pos;
        tmp<surfaceScalarField> rho_neg;

        tmp<surfaceVectorField> rhoU_pos;
        tmp<surfaceVectorField> rhoU_neg;

        tmp<surfaceVectorField> U_pos;
        tmp<surfaceVectorField> U_neg;

        tmp<surfaceScalarField> p_pos;
        tmp<surfaceScalarField> p_neg;

        tmp<surfaceScalarField> a_pos;
        tmp<surfaceScalarField> a_neg;

        tmp<surfaceScalarField> aSf;

        tmp<surfaceScalarField> aphiv_pos;
        tmp<surfaceScalarField> aphiv_neg;

        tmp<surfaceVectorField> devTau;

        //- Optional LTS reciprocal time-step field
        tmp<volScalarField> trDeltaT;


private:

    enum class HyperbolicTimeScheme { legacy, SSPRK2, SSPRK3, SSPRK43 };

    //- Explicit time integration selected in fvSchemes
    HyperbolicTimeScheme hyperbolicTimeScheme_;

    enum class DiffusionTimeScheme { Euler, CrankNicolson };

    DiffusionTimeScheme diffusionTimeScheme_;

    //- Time derivatives at the end of advection, fixed across outer correctors
    tmp<volVectorField> splitDdtU_;
    PtrList<volScalarField> splitDdtY_;
    tmp<volScalarField> splitDdtE_;
    tmp<volScalarField> splitDdtK_;

    //- Full parabolic residual at the start of CN, fixed across PIMPLE passes
    bool diffusionStartCached_ = false;
    tmp<volVectorField> diffusionStartU_;
    PtrList<volScalarField> diffusionStartY_;
    tmp<volScalarField> diffusionStartE_;

    // Private Member Functions

        static HyperbolicTimeScheme readHyperbolicTimeScheme(const fvMesh&);

        static DiffusionTimeScheme readDiffusionTimeScheme(const fvMesh&);

        bool splitEnabled() const;

        bool crankNicolson() const;

        scalar diffusionWeight() const;

        void cacheDiffusionStart();

        void validateSplitConfiguration() const;

        void advanceHyperbolic(const scalar deltaT);

        void advanceSplitChemistry();

        void closeSplitComposition();

        //- Set rDeltaT for LTS
        void setRDeltaT(const surfaceScalarField& amaxSf);

        //- Correct the cached Courant numbers
        void correctCoNum(const surfaceScalarField& amaxSf);

        //- Construct the continuity equation and correct the density
        void correctDensity();

        //- Interpolate field vf according to direction dir
        template<class Type>
        inline tmp<SurfaceField<Type>> interpolate
        (
            const VolField<Type>& vf,
            const surfaceScalarField& dir,
            const word& reconFieldName = word::null
        ) const
        {
            tmp<SurfaceField<Type>> tsf
            (
                fvc::interpolate
                (
                    vf,
                    dir,
                    "reconstruct("
                  + (reconFieldName != word::null ? reconFieldName : vf.name())
                  + ')'
                )
            );

            SurfaceField<Type>& sf = tsf.ref();

            sf.rename(vf.name() + '_' + dir.name());

            return tsf;
        }

        void fluxPredictor();

        tmp<surfaceVectorField> momentumFlux() const;

        tmp<surfaceScalarField> speciesFlux(const volScalarField& Yi) const;

        tmp<surfaceScalarField> energyFlux() const;

        void clearTemporaryFields();


public:

    // Public Data

        //- Reference to the fluid thermophysical properties
        const psiMulticomponentThermo& thermo;

        //- Reference to the pressure field
        const volScalarField& p;

        //- Reference to the continuity density field
        const volScalarField& rho;

        //- Reference to the velocity field
        const volVectorField& U;

        //- Reference to the mass-flux field
        const surfaceScalarField& phi;

        //- Reference to the composition
        const PtrList<volScalarField>& Y;

    //- Runtime type information
    TypeName("multicomponentShockFluid");


    // Constructors

        //- Construct from region mesh
        multicomponentShockFluid(fvMesh& mesh);

        //- Disallow default bitwise copy construction
        multicomponentShockFluid(const multicomponentShockFluid&) = delete;


    //- Destructor
    virtual ~multicomponentShockFluid();


    // Member Functions

        //- Called at the start of the time-step, before the PIMPLE loop
        virtual void preSolve();

        //- Called at the start of the PIMPLE loop to move the mesh
        virtual void moveMesh();

        //- Corrections that follow mesh motion
        virtual void motionCorrector();

        //- Called at the start of the PIMPLE loop
        virtual void prePredictor();

        //- Predict the momentum transport
        virtual void momentumTransportPredictor();

        //- Predict thermophysical transport
        virtual void thermophysicalTransportPredictor();

        //- Construct and optionally solve the momentum equation
        virtual void momentumPredictor();

        //- Construct and solve the energy equation,
        //  convert to temperature
        //  and update thermophysical and transport properties
        virtual void thermophysicalPredictor();

        //- Construct and solve the pressure equation in the PISO loop
        virtual void pressureCorrector();

        //- Correct the momentum transport
        virtual void momentumTransportCorrector();

        //- Correct the thermophysical transport
        virtual void thermophysicalTransportCorrector();

        //- Called after the PIMPLE loop at the end of the time-step
        virtual void postSolve();


    // Member Operators

        //- Disallow default bitwise assignment
        void operator=(const multicomponentShockFluid&) = delete;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace solvers
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
