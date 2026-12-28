// isequal - whether two parallel hybrid automata are equal
//
// They have the same components in the same order (HybridAutomaton::isequal) and the same
// bindings of the inputs. The names are not compared, as in CORA.
//
// Syntax:
//           bool res = pHA.isequal(other);
//           bool res = pHA.isequal(other, tol);
//           bool res = (pHA == other);
//           bool res = (pHA != other);
//
// Inputs:
//           pHA - a parallel hybrid automaton
//           other - a parallel hybrid automaton
//           tol - the tolerance; optional, default: the repository tolerance
//
// Outputs:
//           res - whether the automata are equal
//
// See also: HybridAutomaton::isequal

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/isequal.m
// CORA: hybridDynamics/@parallelHybridAutomaton/eq.m
// CORA: hybridDynamics/@parallelHybridAutomaton/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

bool ParallelHybridAutomaton::isequal(const ParallelHybridAutomaton &other, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg);
    }

    // 1. the tolerance as a number
    const double tol = resolve_tol(tol_arg);
    // 2. the bindings of the inputs
    if (input_binds_ != other.input_binds_) {
        return false;
    }
    // 3. the components in their order
    return std::equal(
        components_.begin(), components_.end(), other.components_.begin(), other.components_.end(),
        [tol](const HybridAutomaton &a, const HybridAutomaton &b) { return a.isequal(b, tol); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
