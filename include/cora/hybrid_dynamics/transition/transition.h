// transition - a jump of a hybrid automaton, as CORA's transition
//
// When the state reaches the guard, it may jump to the location `target` (0-based), mapped by the
// reset. A guard is a polytope or a level set; a box is held as the polytope of its sides, and a
// hyperplane with inequalities (CORA's constrained hyperplane) is a polytope with one equality.
//
// Syntax:
//           Transition trans(guard, reset, target);
//
// Operations:
//           the constructor checks its input (transition.cpp)
//
// See also: cora/hybrid_dynamics/location/location.h, linear_reset.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@transition/transition.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/hybrid_dynamics/linear_reset/linear_reset.h"
#include "cora/hybrid_dynamics/region.h"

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
