// transition - the constructor of a transition, as CORA's transition(guard, reset, target)
//
// A box guard becomes the polytope of its sides.
//
// Syntax:
//           Transition trans(guard, reset, target);
//
// Inputs:
//           guard - a polytope or a box of the pre-state dimension of the reset
//           reset - the linear reset of the jump
//           target - the location after the jump, 0-based
//
// Outputs:
//           trans - the transition
//
// See also: LinearReset, Location

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@transition/transition.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/hybrid_dynamics/transition/transition.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/hybrid_dynamics/linear_reset/linear_reset.h"
#include "cora/hybrid_dynamics/region.h"

#include <cstdint>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Transition::Transition are wrong.
void aux_check_inputs(const Region &guard_, const LinearReset &reset_, int64_t target_) {
    // the guard lives where the reset starts, and the target is a location number
    if (!(region_dim(guard_) == reset_.pre_state_dim())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Transition: the guard has the dimension " + std::to_string(region_dim(guard_)) +
                      ", the reset maps " + std::to_string(reset_.pre_state_dim()));
    }
    if (!(target_ >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Transition: the target must be a location number from 0, got " +
                      std::to_string(target_));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Transition::Transition(Region guard, LinearReset reset, int64_t target)
    : guard_(std::move(guard)), reset_(std::move(reset)), target_(target) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(guard_, reset_, target_);
    }
}

Transition::Transition(const Interval &guard, LinearReset reset, int64_t target)
    : Transition(Polytope(guard), std::move(reset), target) {}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
