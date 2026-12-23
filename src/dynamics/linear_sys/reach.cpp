// reach - the reachable sets of x' = A x + B u from a set, for every input u(t) in U
//
// The time horizon t_final is covered by K = ceil(t_final / time_step) steps. Every u(t) in the
// input set U is a time-varying input; none means no input. The sets over the steps are zonotopes
// (the algorithms differ in how the error of the sets accumulates); alg::Krylov never forms a set
// of the state space and returns the output sets y = C x instead (the states without C), through
// the products of A only, so A may be sparse. With a callback every time-interval set of the Krylov
// algorithm is handed on and nothing is stored (the result has no sets). Raises Error::wrong_value
// if there is no initial set, t_final is not positive and finite, an input set is given without B,
// an option is invalid or the partition does not end at the last state; Error::dimension_mismatch
// if a set has the wrong dimension; Error::not_supported if the problem sets a field that a linear
// system does not use, or for a batch with an input set or with alg::Krylov. A polynomial zonotope
// stays one through every step of alg::Standard and alg::WrappingFree; the other algorithms take
// zonotopes only (a call with another one does not compile).
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg);
//           ReachSet<> R = sys.reach(problem, alg::Standard{.time_step = 0.01});
//           ReachSet<> R = sys.reach(problem, "standard", {{"time_step", 0.01}});
//           ReachSet<> R = sys.reach(problem, custom);
//           ReachSet<> R = sys.reach(problem, alg::Krylov{...}, on_time_interval);
//           ReachSet<PolyZonotope> pR = sys.reach(poly_problem, alg);
//           ReachSet<PolyZonotope> pR = sys.reach(poly_problem, "standard", options);
//
// Inputs:
//           sys - a linear system
//           problem - the reach problem:
//             initial_set - the set X0, a zonotope of dimension n (required)
//             input_set - the set U of u(t), a zonotope of dimension m (needs B), or none
//             t_final - the time horizon, positive and finite
//           poly_problem - the same with initial_set a polynomial zonotope of dimension n
//           alg - the algorithm:
//             alg::Standard       sets over the steps by the homogeneous and the input solution,
//                                 reduced to zonotope_order after each step with an input set;
//                                 proven, with every rounding error, for one system and one
//                                 zonotope in float64 without a gradient (time_step, taylor_terms,
//                                 zonotope_order, curvature)
//             alg::WrappingFree   the input solutions are accumulated as a box (time_step,
//                                 taylor_terms)
//             alg::FromStart      each step maps the solution of the first step forward by e^{A k
//                                 dt}, so the error does not accumulate (time_step, taylor_terms,
//                                 zonotope_order)
//             alg::Decomposition  FromStart on the blocks of a partition of the state, computed
//                                 block by block (the options of FromStart and the partition, whose
//                                 last block ends at state n - 1)
//             alg::Krylov         the output sets from Krylov subspaces of the vectors of X0 and U
//                                 (time_step, taylor_terms, zonotope_order, krylov_error,
//                                 krylov_step)
//           on_time_interval - called with the time-interval set of each step of alg::Krylov, which
//             then keeps no set
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//           name - the name of an algorithm, built in or registered
//             (choices("LinearSys.reach", "alg")), with its options by name: in Python as keywords
//             (sys.reach(problem, "standard", time_step=0.01)) or as a dict
//           options - the options of the named algorithm by name (optional, default none: every
//             option keeps its default)
//
// Outputs:
//           R - the reachable sets:
//             R.time_interval - K sets, the k-th encloses the states over [k dt, (k+1) dt]
//             R.time_point - K + 1 sets, the k-th encloses the states at k dt
//             R.time_step - the step size dt
//           pR - the same, the sets polynomial zonotopes
//
// See also: output_set, simulate, correction_matrix_state
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.
//    [2] A. Girard, C. Le Guernic, O. Maler. "Efficient computation of reachable sets of linear
//        time-invariant systems with inputs", HSCC 2006, LNCS 3927, pp. 257-271.
//    [3] S. Bogomolov, M. Forets, G. Frehse, A. Podelski, C. Schilling. "Decomposing reach set
//        computations with low-dimensional sets and high-dimensional matrices", Information and
//        Computation 289, 2022.
//    [4] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/reach.m
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m
// CORA: contDynamics/@linearSys/private/priv_reach_wrappingfree.m
// CORA: contDynamics/@linearSys/private/priv_reach_fromStart.m
// CORA: contDynamics/@linearSys/private/priv_reach_decomp.m
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/decomposition.h"
#include "cora/dynamics/linear_sys/algorithms/from_start.h"
#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <functional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of LinearSys::reach are wrong.
template <class S>
void aux_check_inputs(const LinearSys &self, const ReachProblem<S> &problem,
                      const alg::ReachOf<LinearSys, S> &alg) {
    self.validate(problem);
    validate_options(alg, problem);
    alg.check(self, problem);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearSys::reach(const ReachProblem<> &problem,
                            const alg::ReachOf<LinearSys> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the reachable sets, computed by the algorithm
    return alg.run(*this, problem);
}

template <>
ReachSet<PolyZonotope> LinearSys::reach(const ReachProblem<PolyZonotope> &problem,
                                        const alg::ReachOf<LinearSys, PolyZonotope> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the reachable polynomial zonotopes, computed by the algorithm
    return alg.run(*this, problem);
}

ReachSet<> LinearSys::reach(const ReachProblem<> &problem, const alg::ReachOf<LinearSys> &alg,
                            const std::function<void(const Zonotope &)> &on_time_interval) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the steps of the algorithm, and the step size that the result records
    alg::Steps<> steps = alg.start(*this, problem);
    ReachSet<> R;
    R.time_step = steps.time_step();
    // 2. each set over a step handed on, none stored
    alg::for_each_step(std::move(steps),
                       [&](const alg::Step<> &step) { on_time_interval(*step.time_interval); });
    // 3. the step size only
    return R;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
