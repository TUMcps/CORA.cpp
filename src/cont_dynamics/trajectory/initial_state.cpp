// initial_state - the initial_state of Trajectory
//
// Syntax:
//           res = T.initial_state();
//
// Inputs:
//           -
//
// Outputs:
//           res - a Tensor
//
// See also: trajectory

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Trajectory, split from trajectory.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Trajectory::initial_state() const {
    detail::InputChecks checks; // ---
    CORA_CHECK(x_.has_value(), Error::empty_property,
               [] { return std::string("trajectory: the states x are not given"); });
    // end of input checks ---

    return x_->slice(1, 0, 1).slice(2, 0, 1).reshape(Shape{M_, x_->shape()[3]});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
