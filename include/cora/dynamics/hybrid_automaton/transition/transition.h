// transition - the class of jumps of a hybrid automaton
//
//           x in guard  =>  x+ = A x + B u + c, to the location target
//
// When the state reaches the guard, it may jump to the location `target` (0-based), mapped by the
// reset. A guard is a polytope or a level set; an interval is held as the polytope of its sides,
// and a hyperplane with inequalities is a polytope with one equality.
//
// Syntax:
//           Transition trans(guard, reset, target);
//           Transition trans(box, reset, target);
//
// Inputs:
//           guard - the region in which the transition may fire: a polytope or a level set, of the
//             dimension of the state before the jump
//           box - an interval as the guard; it is held as the polytope of its sides
//           reset - the linear reset of the jump
//           target - the location after the jump, numbered from 0
//
// Outputs:
//           trans - the transition that jumps to target from every state in the guard, mapped by
//             the reset
//
// See also: location.h, linear_reset.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@transition/transition.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>

namespace cora::dynamics {

/// A jump of a hybrid automaton: a guard, a reset and a target location.
class Transition {
  private:
    // Data ----------------------------------------------------------------------------------------

    Region guard_;      ///< the region in which the transition may fire
    LinearReset reset_; ///< the reset map applied by the jump
    int64_t target_;    ///< the index of the target location

  public:
    // Construction --------------------------------------------------------------------------------

    /// The jump to the location `target` (0-based) through `guard`, mapped by `reset`; the
    /// dimension of the guard is that of the state before the jump.
    Transition(Region guard, LinearReset reset, int64_t target);

    /// The transition of a guard, a reset and the target location.
    Transition(const sets::Interval &guard, LinearReset reset, int64_t target);


    // Basic ---------------------------------------------------------------------------------------

    /// The guard of the transition.
    const Region &guard() const noexcept { return guard_; }

    /// The reset of the transition.
    const LinearReset &reset() const noexcept { return reset_; }

    /// The index of the target location.
    int64_t target() const noexcept { return target_; }
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
