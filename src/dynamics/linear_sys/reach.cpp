// reach - the reachable sets of x' = A x + B u from a set, for every input u(t) in U
//
// The time horizon t_final is covered by K = ceil(t_final / time_step - 1e-9) steps of horizon_step
// (time_step, or the next double whose K steps reach t_final). Every u(t) in U is a time-varying
// input; none means no input. The sets over the steps are zonotopes (the algorithms differ in how
// their error accumulates); alg::Krylov never forms a set of the state space and returns the output
// sets y = C x (the states without C), through products of A only, so A may be sparse. With a
// callback it hands on every time-interval set and stores none. Raises Error::wrong_value without
// an initial set, for a t_final that is not positive and finite, an input set without B, an invalid
// option or a partition that does not end at the last state; Error::dimension_mismatch for a set of
// the wrong dimension; Error::not_supported for a field a linear system does not use, or a batch
// with an input set or with alg::Krylov. A polynomial zonotope stays one through alg::Standard and
// alg::WrappingFree; the others take zonotopes only.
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
//             alg::Adaptive       the output sets, each at most `error` from the exact one: the
//             steps
//                                 and the reduction are tuned to it (error)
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
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/reach.m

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
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_vectors.h"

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

/// The sets of the algorithm for the canonical system and problem, which are the given ones if the
/// system has none of the terms c, D, k, E and F.
template <class S>
ReachSet<S> aux_run(const LinearSys &sys, const ReachProblem<S> &problem,
                    const alg::ReachOf<LinearSys, S> &alg) {
    const auto canonical = priv_canonical_problem(sys, problem);
    return canonical ? alg.run(canonical->sys, canonical->problem) : alg.run(sys, problem);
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

    // 1. sets of tensors enter as sets of vectors
    if (const auto flat = priv_vectors(problem)) {
        return reach(*flat, alg);
    }

    // 2. the reachable sets, computed by the algorithm
    return aux_run(*this, problem, alg);
}

template <>
ReachSet<PolyZonotope> LinearSys::reach(const ReachProblem<PolyZonotope> &problem,
                                        const alg::ReachOf<LinearSys, PolyZonotope> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. sets of tensors enter as sets of vectors
    if (const auto flat = priv_vectors(problem)) {
        return reach(*flat, alg);
    }

    // 2. the reachable polynomial zonotopes, computed by the algorithm
    return aux_run(*this, problem, alg);
}

ReachSet<> LinearSys::reach(const ReachProblem<> &problem, const alg::ReachOf<LinearSys> &alg,
                            const std::function<void(const Zonotope &)> &on_time_interval) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. sets of tensors enter as sets of vectors
    if (const auto flat = priv_vectors(problem)) {
        return reach(*flat, alg, on_time_interval);
    }

    // 2. the canonical system and problem, as for the call above; the steps refer to them
    const auto canonical = priv_canonical_problem(*this, problem);
    // 3. the steps of the algorithm, and the step size that the result records
    alg::Steps<> steps =
        canonical ? alg.start(canonical->sys, canonical->problem) : alg.start(*this, problem);
    ReachSet<> R;
    R.time_step = steps.time_step();
    // 4. each set over a step handed on, none stored
    alg::for_each_step(std::move(steps),
                       [&](const alg::Step<> &step) { on_time_interval(*step.time_interval); });
    // 5. the step size only
    return R;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
