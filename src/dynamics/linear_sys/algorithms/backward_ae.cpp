// backward_ae - the algorithm "backward_ae" of LinearSys::reach_backward
//
// The checks of the problem and the dispatch to the time-point and time-interval computations: the
// target must be a polytope of inequalities of the dimension of the system, the input set needs B
// and the dimension of its columns, the disturbance set the dimension of the state, and t_final at
// least one step. The result holds the set at -t_final as time_point[0]. A set with NaN or infinite
// entries is Error::reach_set_explosion.
//
// Syntax:
//           ReachSet<Set> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a linear system
//           problem - target_set, input_set (needs B), disturbance_set and t_final
//
// Outputs:
//           R.time_point - the set at -t_final (time "point")
//           R.time_interval - one set per step (time "interval")
//           R.time_step - the step size dt
//
// Guarantee: outer
//
// See also: backward_ae.h, LinearSys::reach_backward
//
// References:
//    [1] M. Wetzlinger, M. Althoff. "Backward reachability analysis of perturbed continuous-time
//        linear systems using set propagation", arXiv:2310.19083, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/reachBackward.m
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timeinterval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/backward_ae.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/sets/set.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_reach_backward.h"


using namespace cora::sets;

namespace cora::dynamics::alg {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sets over the steps (time "interval"), else the set at -t_final.
void aux_fill(ReachSet<Set> &R, const BackwardAe &alg, const LinearSys &sys,
              const BackwardProblem &problem) {
    if (alg.time == "interval") {
        R.time_interval =
            priv_reach_backward_ae_timeinterval(sys, problem, alg.time_step, alg.taylor_terms);
    } else {
        R.time_point.push_back(priv_reach_backward_ae_timepoint(
            sys, problem, alg.time_step, alg.taylor_terms, alg.approximation == "inner"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void BackwardAe::validate_across() const {
    // 1. the intervals have an outer approximation only
    if (time == "interval" && approximation != "outer") {
        CORA_FAIL(Error::not_supported, "the time intervals have an outer approximation only, got "
                                        "approximation '" +
                                            approximation + "'");
    }
}

void BackwardAe::check(const LinearSys &sys, const BackwardProblem &problem) const {
    // 1. the problem fits the system
    priv_check_backward(sys, problem, time_step);
}

ReachSet<Set> BackwardAe::run(const LinearSys &sys, const BackwardProblem &problem) const {
    // 1. the terms c and E are in the sets here; the step size
    priv_require_canonical(sys);
    ReachSet<Set> R;
    R.time_step = time_step;
    // 2. the sets over the steps, or the set at -t_final
    aux_fill(R, *this, sys, problem);
    // 3. the result
    return R;
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
