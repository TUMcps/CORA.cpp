// initial_state - the first state of every trajectory
//
// The state at the first time point of the first realization of each trajectory. Raises
// Error::empty_property if the trajectories have no states.
//
// Syntax:
//           Tensor x0 = T.initial_state();
//
// Inputs:
//           T - the trajectories, with states
//
// Outputs:
//           x0 - the initial states, one row per trajectory (M, n)
//
// See also: points_at, trajectory

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Trajectory, split from trajectory.cpp
// CORA.cpp: coracpp/global/trajectory_data

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Trajectory::initial_state are wrong.
void aux_check_inputs(const std::optional<Tensor> &x) {
    if (!(x.has_value())) {
        CORA_FAIL(Error::empty_property, std::string("the states x are not given"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Trajectory::initial_state() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x_);
    }

    // 1. the first state of every trajectory
    return x_->slice(1, 0, 1).slice(2, 0, 1).reshape(Shape{M_, x_->shape()[3]});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
