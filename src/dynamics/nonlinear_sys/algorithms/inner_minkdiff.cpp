// inner_minkdiff - the algorithm "inner_minkdiff" of NonlinearSys::reach
//
// Each step is the Minkowski difference of the solution of the linearized system and that of the
// linearization error (priv_lin_reach_inner), so every state of the set stays reachable whatever
// the error does [1]. The initial set is a polytope; the sets at the step times are polytopes.
// There are no sets over the steps: convex hulls of two differences are not inner
// (priv_lin_reach_inner). The steps cover [0, t_final] in
// floor(t_final / time_step) steps. If the set becomes empty the run stops (completed is false)
// and the sets until then are returned.
//
// Syntax:
//           ReachSet<Set> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a nonlinear system
//           problem - initial_set (a polytope), input_set and t_final
//
// Outputs:
//           R.time_point - the inner approximation at 0, dt, 2 dt, ... (polytopes)
//           R.time_interval - empty
//           R.time_step - the step size dt
//
// Guarantee: inner
//
// See also: inner_minkdiff.h, NonlinearSys::reach, Polytope::mink_diff
//
// References:
//    [1] M. Wetzlinger, A. Kulmburg, M. Althoff. "Inner approximations of reachable sets for
//        nonlinear systems using the Minkowski difference", IEEE Control Systems Letters, 2024.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/reachInner.m
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerMinkdiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/inner_minkdiff.h"
#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_check_problem.h"
#include "dynamics/nonlinear_sys/private/priv_inner.h"
#include "global/horizon_step.h"

#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Appends the steps from the polytope X with the error `error`, until the horizon or an empty set.
void aux_steps(ReachSet<Set> &R, const NonlinearSys &sys, const ReachProblem<Polytope> &problem,
               const InnerMinkdiff &alg) {
    // 1. the start set and the error 0
    Polytope X = *problem.initial_set;
    Tensor error = X.interval().center().expand_dims(-1).zeros_like();
    // 2. the steps, each from the one before
    const int steps = priv_num_steps(problem.t_final, alg.time_step);
    for (int k = 0; k < steps; ++k) {
        const std::optional<InnerStep> step =
            priv_lin_reach_inner(sys, X, error, problem.input_set, alg);
        // an empty set ends the run
        if (!step) {
            R.completed = false;
            return;
        }
        X = step->time_point;
        error = step->error;
        R.time_point.emplace_back(X);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void InnerMinkdiff::check(const NonlinearSys &sys, const ReachProblem<Polytope> &problem) const {
    // 1. the horizon holds a step
    if (!(problem.t_final >= time_step)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be at least one time_step, got " + std::to_string(problem.t_final));
    }
    // 2. the start set
    const Polytope &X0 = *problem.initial_set;
    // 3. it is one polytope of the states
    if (!(X0.dim() == sys.dim() && X0.constraints().A.shape().size() == 2)) {
        CORA_FAIL(Error::not_supported, "the initial set must be one polytope of the dimension " +
                                            std::to_string(sys.dim()));
    }
    // 4. and bounded
    if (!X0.is_bounded()) {
        CORA_FAIL(Error::not_supported, "the initial set must be bounded");
    }
    // 5. the input set
    sys.validate_inputs(problem.input_set);
}

ReachSet<Set> InnerMinkdiff::run(const NonlinearSys &sys,
                                 const ReachProblem<Polytope> &problem) const {
    // 1. the step whose steps reach t_final
    const InnerMinkdiff alg = on_horizon(*this, problem.t_final);
    // 2. the start set is the first set at a step time
    ReachSet<Set> R;
    R.time_step = alg.time_step;
    R.time_point.emplace_back(*problem.initial_set);
    // 3. the steps
    aux_steps(R, sys, problem, alg);
    // 4. the sets
    return R;
}

} // namespace cora::dynamics::alg

namespace cora::dynamics {
// The reach from a polytope -----------------------------------------------------------------------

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
