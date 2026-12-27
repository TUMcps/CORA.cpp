// reach - the laws of the states of a linear system driven by white noise
//
// The state at a time t_k is Gaussian; the result at t_k holds its mean, for every initial law of
// the initial set and every input u(t) in the input set, and its covariance, exact up to rounding.
// Over a step, the confidence set zonotope() of the result holds that of the law at every time of
// the step; the covariance of the result alone is not that of a law.
//
// Syntax:
//           ReachSet<ProbZonotope> R = sys.reach(problem, alg);
//           ReachSet<ProbZonotope> R = sys.reach(problem, name);
//           ReachSet<ProbZonotope> R = sys.reach(problem, name, options);
//
// Inputs:
//           sys - a linear system driven by white noise, of dimension n
//           problem - the reach problem:
//             initial_set - the initial laws, a probabilistic zonotope of dimension n (required)
//             input_set - the set of u(t), a zonotope of dimension m; none: the input 0
//             t_final - the time horizon, finite and positive
//           alg - alg::ProbStandard
//           name - the name of the algorithm
//           options - its options by name; optional, default: those of the algorithm
//
// Outputs:
//           R.time_interval - the laws over each step
//           R.time_point - the initial laws and those at the end of each step
//           R.time_step - the step size
//
// Guarantee: outer
//
// See also: init_reach, post, simulate_random
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "dynamics/dynamics/private/priv_check_reach_sets.h"

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinProbSys::reach are wrong.
void aux_check_inputs(const LinProbSys &self, const ReachProblem<ProbZonotope> &problem,
                      const alg::ReachOf<LinProbSys, ProbZonotope> &alg) {
    validate_options(alg, problem);
    reject_unused(problem, Uses::nothing);
    priv_check_reach_sets(problem, self.dim(), self.input_dim());
    alg.check(self, problem);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<ProbZonotope> LinProbSys::reach(const ReachProblem<ProbZonotope> &problem,
                                         const alg::ReachOf<LinProbSys, ProbZonotope> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the laws, computed by the algorithm
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
