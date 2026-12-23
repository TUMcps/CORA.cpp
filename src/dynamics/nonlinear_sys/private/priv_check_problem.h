// priv_check_problem - the check of the problem of a reach of a nonlinear system
//
// Raises Error::not_supported for a field that the system does not use, Error::wrong_value without
// an initial set or for a horizon that is not positive and finite.
//
// Syntax:
//           priv_check_reach_problem(problem);
//
// Inputs:
//           problem - the reach problem of the system, of any class of start set
//
// Outputs:
//           none
//
// See also: reach, reach_inner
//
// References: none

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// CORA.cpp only: the input check of nonlinearSys/reach and reachInner

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"

#include <cmath>

namespace cora::dynamics {

/// Raises if the problem of a reach is wrong: the fields of the problem the system uses, a start
/// set, and a positive, finite horizon.
template <class S>
void priv_check_reach_problem(const ReachProblem<S> &problem) {
    reject_unused(problem, Uses::nothing);
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("the problem needs an initial_set"));
    }
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be positive and finite, got " + std::to_string(problem.t_final));
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
