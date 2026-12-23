// reach_inner - an inner approximation of the reachable set of a nonlinear system
//
// From a polytope of initial states, the sets at the step times that the algorithm computes hold
// only states that are reached [1]; the run stops early if one is empty.
//
// Syntax:
//           R = sys.reach(problem, inner, options);
//
// Inputs:
//           sys - a nonlinear system with n states and m inputs
//           problem - the reach problem: initial_set is a bounded polytope of dimension n;
//             input_set is one zonotope of dimension m, none for no input; t_final is the time
//             horizon; Error::wrong_value is raised without an initial_set or for a t_final that is
//             not positive and finite, Error::not_supported for a field that is set but not used
//           inner - alg::InnerMinkdiff: reads time_step, tensor_order, error_order and
//             intermediate_order; an option out of range raises Error::wrong_value
//
// Outputs:
//           R - time_point[k] (a polytope) holds states that are reached at k dt, no sets over the
//             steps; completed false if the run stopped at an empty set
//
// See also: reach
//
// References:
//    [1] M. Wetzlinger, A. Kulmburg, M. Althoff. "Inner approximations of reachable sets for
//        nonlinear systems using the Minkowski difference", IEEE Control Systems Letters, 2024.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/reachInner.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_minkdiff.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/settings.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "dynamics/nonlinear_sys/private/priv_check_problem.h"

namespace cora::dynamics {

using namespace cora::sets;

// ===========================================  MAIN  =========================================== //

ReachSet<Set> NonlinearSys::reach(const ReachProblem<Polytope> &problem,
                                  const alg::InnerReachOf &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_reach_problem(problem);
        validate_options(alg, problem);
        alg.check(*this, problem);
    }

    // 1. the inner approximation, computed by the algorithm
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
