// lift - a transition of some states as a transition of more states
//
// The guard of n states becomes one of N states (the states state_bind, the others free), and the
// reset is lifted (LinearReset::lift, NonlinearReset::lift); the target and the label stay. A
// parallel hybrid automaton lifts the transitions of its components to the joint state.
//
// Raises as the lift of the reset does.
//
// Syntax:
//           lifted = trans.lift(N, M, state_bind, input_bind, identity);
//
// Inputs:
//           trans - a transition of n states with a reset of m inputs
//           N - the number of states of the result
//           M - the number of inputs of the result
//           state_bind - where the n states are among the N (0-based)
//           input_bind - where the m inputs are among the M (0-based)
//           identity - whether the reset keeps the other states (else sets them to 0)
//
// Outputs:
//           lifted - the transition of N states
//
// See also: Transition::synchronize, LinearReset::lift

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Johann Schoepfer, Mark Wetzlinger
// CORA: hybridDynamics/@transition/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "dynamics/hybrid_automaton/private/priv_regions.h"

#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Transition Transition::lift(int64_t N, int64_t M, const std::vector<int64_t> &state_bind,
                            const std::vector<int64_t> &input_bind, bool identity) const {
    // 1. the reset in the large space (it checks the binds)
    Reset reset = std::visit(
        [&](const auto &r) { return Reset(r.lift(N, M, state_bind, input_bind, identity)); },
        reset_);
    // 2. the guard in the large space, the other states free
    Region guard = priv_region_lift(guard_, N, state_bind);
    // 3. the same target and label
    return Transition(std::move(guard), std::move(reset), target_, label_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
