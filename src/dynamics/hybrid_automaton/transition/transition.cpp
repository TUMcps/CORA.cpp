// transition - the constructors of a transition
//
//           x in guard  =>  x+ = r(x, u), to the location target
//
// An interval guard becomes the polytope of its sides; the label is kept as given. Raises
// Error::wrong_input_in_constructor if the guard has another dimension than the state before the
// reset, or the target is negative.
//
// Syntax:
//           Transition trans(guard, reset, target);
//           Transition trans(guard, reset, target, label);
//           Transition trans(box, reset, target);
//
// Inputs:
//           guard - the region in which the transition may fire: a polytope or a level set, of the
//             dimension of the state before the jump
//           box - an interval as the guard; it is held as the polytope of its sides
//           reset - the reset of the jump, a LinearReset or a NonlinearReset
//           target - the location after the jump, numbered from 0
//           label - the synchronization label, any string; optional, default: "" (none)
//
// Outputs:
//           trans - the transition that jumps to target from every state in the guard, mapped by
//             the reset
//
// See also: transition.h, LinearReset, Location

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@transition/transition.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/hybrid_automaton/private/priv_regions.h"

#include <cstdint>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Transition::Transition are wrong.
void aux_check_inputs(const Region &guard_, const Reset &reset_, int64_t target_) {
    // the guard lives where the reset starts, and the target is a location number
    if (!(region_dim(guard_) == reset_pre_state_dim(reset_))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the guard has the dimension " + std::to_string(region_dim(guard_)) +
                      ", the reset maps " + std::to_string(reset_pre_state_dim(reset_)));
    }
    if (!(target_ >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the target must be a location number from 0, got " + std::to_string(target_));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Transition::Transition(Region guard, Reset reset, int64_t target, std::string label)
    : guard_(std::move(guard)), reset_(std::move(reset)), target_(target),
      label_(std::move(label)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(guard_, reset_, target_);
    }
}

Transition::Transition(const Interval &guard, Reset reset, int64_t target, std::string label)
    : Transition(Polytope(guard), std::move(reset), target, std::move(label)) {}

bool Transition::is_instant() const { return priv_region_is_fullspace(guard_); }

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
