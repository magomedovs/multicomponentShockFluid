/*---------------------------------------------------------------------------*\
  Copyright (C) 2026 Shamil Magomedov
  Crank-Nicolson reference residuals for split implicit transport.
  These are evaluated once, before any diffusion equation changes its field.
\*---------------------------------------------------------------------------*/

#include "multicomponentShockFluid.H"
#include "fvcDiv.H"
#include "linear.H"

void Foam::solvers::multicomponentShockFluid::cacheDiffusionStart()
{
    Info<< "Diffusion time scheme: CrankNicolson (Strang splitting)" << endl;

    // The operator includes boundary contributions and any fvModels source.
    // Applying a matrix to its field evaluates (A*q - source)/cellVolume.
    fvVectorMatrix momentumOperator(-fvModels().source(rho, U_));
    tmp<fvVectorMatrix> stress;
    if (!inviscid)
    {
        stress = momentumTransport->divDevTau(U_);
        momentumOperator += stress();
    }
    diffusionStartU_ = momentumOperator & U_;

    diffusionStartY_.setSize(Y_.size());
    forAll(Y_, i)
    {
        volScalarField& Yi = Y_[i];
        if (thermo_.solveSpecie(i))
        {
            fvScalarMatrix speciesOperator(-fvModels().source(rho, Yi));
            if (!inviscid)
            {
                speciesOperator += thermophysicalTransport->divj(Yi);
            }
            diffusionStartY_.set(i, (speciesOperator & Yi).ptr());
        }
    }

    volScalarField& e = thermo_.he();
    fvScalarMatrix energyOperator(-fvModels().source(rho, e));
    if (!inviscid)
    {
        energyOperator += thermophysicalTransport->divq(e);
        // Match the total-energy equation: heat flux and viscous work must
        // both use the same old endpoint as the momentum diffusion operator.
        energyOperator += fvc::div(stress->flux() & linearInterpolate(U_));
    }
    diffusionStartE_ = energyOperator & e;

    diffusionStartCached_ = true;
}

// ************************************************************************* //
