// reach_backward - the states of a linear system from which a target set is reached
//
// For the target set X_end, the input set U and the disturbance set W, the backward reachable set
// at -t_final holds the start states x_0 for which the state reaches X_end at t_final, where the
// quantifiers over the input u() and the disturbance w() are chosen by the algorithm: "forall u()
// exists w()" (alg::BackwardAe, the minimal set) or "exists u() forall w()" (alg::BackwardEa, the
// maximal set). The algorithm
// computes the sets, outer or inner as its options say [1]. The result stores them with the step
// size; time_point[0] is the set at -t_final.
//
// Syntax:
//           ReachSet<Set> R = sys.reach_backward(problem, alg);
//           ReachSet<Set> R = sys.reach_backward(problem, name);
//           ReachSet<Set> R = sys.reach_backward(problem, name, options);
//
// Inputs:
//           sys - a linear system
//           problem - the target set, the input set (needs B), the disturbance set, t_final
//           alg - the algorithm: a struct of alg::LinearBackward, or one of one's own
//           name - the name of an algorithm: "backward_ae" or "backward_ea"
//           options - the options by name; optional, default: none
//
// Outputs:
//           R.time_point - the set at -t_final (a polytope, a constrained zonotope or empty)
//           R.time_interval - one set per step, with time "interval"
//           R.time_step - the step size
//
// See also: backward_ae.h, backward_ea.h, backward_problem.h
//
// References:
//    [1] M. Wetzlinger, M. Althoff. "Backward reachability analysis of perturbed continuous-time
//        linear systems using set propagation", arXiv:2310.19083, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/reachBackward.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_backward.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"
#include "cora/sets/set.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of LinearSys::reach_backward are wrong.
void aux_check_inputs(const LinearSys &self, const BackwardProblem &problem,
                      const alg::BackwardOf &alg) {
    alg.validate();
    alg.check(self, problem);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<sets::Set> LinearSys::reach_backward(const BackwardProblem &problem,
                                              const alg::BackwardOf &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the offset c in the input set, the disturbance set in the state space
    const auto canonical = priv_canonical_problem(*this, problem);
    // 2. the backward reachable sets, computed by the algorithm
    return canonical ? alg.run(canonical->sys, canonical->problem) : alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
