// backward_problem - what LinearSys::reach_backward is asked
//
// The target set that the trajectories must reach at t_final, the input set U (in the input space
// of B) and the disturbance set W (in the state space), over a horizon of t_final seconds
// backward in time.
//
// Syntax:
//           BackwardProblem problem{.target_set = X_end, .input_set = U, .t_final = 1.0};
//
// See also: linear_sys.h, algorithms/backward_ae.h, algorithms/backward_ea.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA passes the target set as the initial set of the parameters.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>
#include <tuple>

namespace cora::dynamics {
/// What reach_backward is asked: the states from which the target is reached at t_final.
struct BackwardProblem {
    /// The target set X_end, a polytope of halfspaces (no equalities), required.
    std::optional<sets::Polytope> target_set = std::nullopt;
    /// The set U of the input u(t), in the input space of B; none: no input.
    std::optional<sets::Zonotope> input_set = std::nullopt;
    /// The set W of the disturbance w(t), added to the state derivative as E w, or as w without E;
    /// none: no disturbance.
    std::optional<sets::Zonotope> disturbance_set = std::nullopt;
    double t_final = 0; ///< the time horizon, positive

    /// The fields of the problem: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("target_set", &BackwardProblem::target_set),
                               field("input_set", &BackwardProblem::input_set),
                               field("disturbance_set", &BackwardProblem::disturbance_set),
                               field("t_final", &BackwardProblem::t_final));
    }
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
