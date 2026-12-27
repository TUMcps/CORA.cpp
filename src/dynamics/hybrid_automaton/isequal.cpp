// isequal - whether two hybrid automata are equal
//
// They have the same number of locations and location i of one is equal to location i of the other
// (Location::isequal). The names are not compared, as in CORA.
//
// Syntax:
//           bool res = HA.isequal(other);
//           bool res = HA.isequal(other, tol);
//           bool res = (HA == other);
//           bool res = (HA != other);
//
// Inputs:
//           HA - a hybrid automaton
//           other - a hybrid automaton
//           tol - the tolerance; optional, default: the repository tolerance
//
// Outputs:
//           res - whether the automata are equal
//
// See also: Location::isequal, ParallelHybridAutomaton::isequal

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@hybridAutomaton/isequal.m
// CORA: hybridDynamics/@hybridAutomaton/eq.m
// CORA: hybridDynamics/@hybridAutomaton/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

bool HybridAutomaton::isequal(const HybridAutomaton &other, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg);
    }

    // 1. the tolerance as a number
    const double tol = resolve_tol(tol_arg);
    // 2. the locations in their order
    return std::equal(locations_.begin(), locations_.end(), other.locations_.begin(),
                      other.locations_.end(),
                      [tol](const Location &a, const Location &b) { return a.isequal(b, tol); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
