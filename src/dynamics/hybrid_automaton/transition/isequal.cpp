// isequal - whether two transitions are equal
//
// The targets and labels agree, the resets are equal (LinearReset::isequal, a nonlinear one as
// functions) and the guards are equal regions: polytopes as sets, level sets by their constraints.
// A polytope and a level set are not equal.
//
// Syntax:
//           bool res = transition.isequal(other);
//           bool res = transition.isequal(other, tol);
//           bool res = (transition == other);
//           bool res = (transition != other);
//
// Inputs:
//           transition - a transition
//           other - a transition
//           tol - the tolerance; optional, default: the repository tolerance
//
// Outputs:
//           res - whether the transitions are equal
//
// See also: Location::isequal

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@transition/isequal.m
// CORA: hybridDynamics/@transition/eq.m
// CORA: hybridDynamics/@transition/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"

#include <variant>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

bool region_isequal(const Region &a, const Region &b, double tol) {
    // 1. two kinds of regions differ
    if (a.index() != b.index()) {
        return false;
    }
    // 2. polytopes compare as sets
    if (const auto *P = std::get_if<sets::Polytope>(&a)) {
        // the same points
        return P->isequal(std::get<sets::Polytope>(b), tol);
    }
    // 3. level sets by their constraints
    return std::get<sets::LevelSet>(a).isequal(std::get<sets::LevelSet>(b), tol);
}

bool Transition::isequal(const Transition &other, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg);
    }

    // 1. the tolerance as a number
    const double tol = resolve_tol(tol_arg);
    // 2. the same target and label
    if (target_ != other.target_ || label_ != other.label_) {
        return false;
    }
    // 3. the same reset
    const bool reset = std::visit([&](const auto &a, const auto &b) { return a.isequal(b, tol); },
                                  reset_, other.reset_);
    // 4. and the same guard
    return reset && region_isequal(guard_, other.guard_, tol);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
