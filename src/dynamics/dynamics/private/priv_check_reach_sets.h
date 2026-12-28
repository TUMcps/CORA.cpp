// priv_check_reach_sets - the sets and the horizon of a reach problem, checked
//
// The initial set is there and has the dimension of the states, an input set that of the inputs,
// and the horizon is finite and positive.
//
// Syntax:
//           priv_check_reach_sets(problem, n, m);
//
// Inputs:
//           problem - the reach problem
//           n - the number of states
//           m - the number of inputs
//
// Outputs:
//           error - raised if the sets or the horizon do not fit; else nothing
//
// See also: LinProbSys::reach, NonlinParamSys::reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA checks the parameters in validateOptions

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace cora::dynamics {

/// Raises Error::dimension_mismatch or Error::wrong_value if the sets or the horizon do not fit.
template <class S>
void priv_check_reach_sets(const ReachProblem<S> &problem, int64_t n, int64_t m) {
    if (!problem.initial_set || problem.initial_set->dim() != n ||
        (problem.input_set && problem.input_set->dim() != m)) {
        CORA_FAIL(Error::dimension_mismatch, "needs an initial_set of the " + std::to_string(n) +
                                                 " states and, if any, an input_set of the " +
                                                 std::to_string(m) + " inputs");
    }
    if (!(std::isfinite(problem.t_final) && problem.t_final > 0)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be finite and positive, got " + std::to_string(problem.t_final));
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
