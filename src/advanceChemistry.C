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
#include "subCycleTime.H"

namespace Foam
{
namespace
{

// Standard chemistry integrates from oldTime(). Present the incoming split
// state there temporarily without shifting the physical old-time chain.
class reactionFieldHistory
{
    volScalarField& field_;
    volScalarField& old_;
    const label fieldTimeIndex_;
    const label oldTimeIndex_;
    scalarField internal_;
    List<scalarField> boundary_;

public:

    explicit reactionFieldHistory(volScalarField& field)
    :
        field_(field),
        old_(field.oldTimeRef()),
        fieldTimeIndex_(field.timeIndex()),
        oldTimeIndex_(old_.timeIndex()),
        internal_(old_.primitiveField()),
        boundary_(old_.boundaryField().size())
    {
        forAll(boundary_, patchi)
        {
            boundary_[patchi] = old_.boundaryField()[patchi];
        }
    }

    void useIncomingState(const label timeIndex)
    {
        field_.timeIndex() = timeIndex;
        old_.timeIndex() = timeIndex;
        old_.primitiveFieldRef() = field_.primitiveField();
        old_.boundaryFieldRefNoStoreOldTimes() == field_.boundaryField();
    }

    ~reactionFieldHistory()
    {
        // The subcycle clock has already been restored. Set the index before
        // taking a mutable reference, then restore the original time labels.
        old_.timeIndex() = field_.time().timeIndex();
        old_.primitiveFieldRef().transfer(internal_);
        auto& boundary = old_.boundaryFieldRefNoStoreOldTimes();
        forAll(boundary_, patchi)
        {
            boundary[patchi] == boundary_[patchi];
        }
        old_.timeIndex() = oldTimeIndex_;
        field_.timeIndex() = fieldTimeIndex_;
    }
};

}
}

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
    const scalar dt,
    const label halfStep
)
{
    const word& model = reaction->type();
    if (model == "none")
    {
        return;
    }

    Info<< "Advancing chemistry (" << model << ", half-step " << halfStep
        << "/2), dt = " << dt << " s" << endl;

    // Reaction closures can read the incoming mass flux.
    evaluateAdvectiveFlux();

    const scalarField storage
    (
        rho_.primitiveField()*mesh.V().primitiveField()/dt
    );

    volScalarField& e = thermo_.he();
    fvScalarMatrix EEqn(e, dimEnergy/dimTime);
    EEqn.diag() = storage;
    EEqn.source() = storage*e.primitiveField();

    PtrList<fvScalarMatrix> speciesEqns(Y_.size());
    {
        PtrList<reactionFieldHistory> history(3 + Y_.size());
        history.set(0, new reactionFieldHistory(rho_));
        history.set(1, new reactionFieldHistory(p_));
        history.set(2, new reactionFieldHistory(thermo_.T()));
        forAll(Y_, i)
        {
            history.set(3 + i, new reactionFieldHistory(Y_[i]));
        }

        Time& clock = const_cast<Time&>(runTime);
        const scalar physicalEndTime = clock.value();
        subCycleTime chemistryClock(clock, 2);

        // The stock reaction model reads deltaT and caches by timeIndex.
        // Give each half-step its own index and end time. The subcycle
        // restores the physical clock before the source matrices are solved.
        clock.setTime
        (
            physicalEndTime - (2 - halfStep)*dt,
            clock.timeIndex() + halfStep
        );
        forAll(history, i)
        {
            history[i].useIncomingState(clock.timeIndex());
        }
        reaction->correct();
        EEqn -= reaction->Qdot();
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
