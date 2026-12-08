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
// system does not use, or for a batch with an input set or with alg::Krylov.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg);
//           ReachSet<> R = sys.reach(problem, alg::Krylov{...});
//           ReachSet<> R = sys.reach(problem, custom);
//           ReachSet<> R = sys.reach(problem, alg::Krylov{...}, on_time_interval);
//
// Inputs:
//           sys - a linear system
//           problem - the reach problem:
//             initial_set - the set X0, a zonotope of dimension n (required)
//             input_set - the set U of u(t), a zonotope of dimension m (needs B), or none
//             t_final - the time horizon, positive and finite
//           alg - the algorithm:
//             alg::Standard       sets over the steps by the homogeneous and the input solution,
//                                 reduced to zonotope_order after each step with an input set
//                                 (time_step, taylor_terms, zonotope_order)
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
//
// Outputs:
//           R - the reachable sets:
//             R.time_interval - K sets, the k-th encloses the states over [k dt, (k+1) dt]
//             R.time_point - K + 1 sets, the k-th encloses the states at k dt
//             R.time_step - the step size dt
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

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/reach.m
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m
// CORA: contDynamics/@linearSys/private/priv_reach_wrappingfree.m
// CORA: contDynamics/@linearSys/private/priv_reach_fromStart.m
// CORA: contDynamics/@linearSys/private/priv_reach_decomp.m
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cont_dynamics/linear_sys/private/priv_block.h"
#include "cont_dynamics/linear_sys/private/priv_krylov.h"
#include "cora/cont_dynamics/algorithms/custom.h"
#include "cora/cont_dynamics/algorithms/decomposition.h"
#include "cora/cont_dynamics/algorithms/from_start.h"
#include "cora/cont_dynamics/algorithms/krylov.h"
#include "cora/cont_dynamics/algorithms/linear_reach.h"
#include "cora/cont_dynamics/algorithms/standard.h"
#include "cora/cont_dynamics/algorithms/wrapping_free.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"

#include <functional>
#include <memory>
#include <string>
#include <variant>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps ---------------------------------------------------------------------------------------

/// The step's propagation e^{A dt}, its correction matrix F and the number of steps.
struct Step {
    Tensor e_adt;
    Interval F;
    int steps;
};

Step aux_step(const LinearSys &sys, double time_step, int taylor_terms, double t_final) {
    return {(sys.A() * time_step).expm(), sys.correction_matrix_state(time_step, taylor_terms),
            priv_num_steps(t_final, time_step)};
}

// The sets of the algorithm, without the step size that the result records.
ReachSet<> aux_reach(const LinearSys &sys, const ReachProblem<> &problem,
                     const alg::LinearReach &alg) {
    const Zonotope &X0 = *problem.initial_set;
    const double t_final = problem.t_final;
    // from_start is decomposition with the whole state as one block
    if (const auto *a = std::get_if<alg::FromStart>(&alg)) {
        return priv_reach_from_start(sys, X0, problem.input_set, a->time_step, a->taylor_terms,
                                     a->zonotope_order, priv_one_block(sys.dim()),
                                     priv_num_steps(t_final, a->time_step));
    }
    if (const auto *a = std::get_if<alg::Decomposition>(&alg)) {
        return priv_reach_from_start(sys, X0, problem.input_set, a->time_step, a->taylor_terms,
                                     a->zonotope_order, a->partition,
                                     priv_num_steps(t_final, a->time_step));
    }
    if (problem.input_set) {
        // The step's propagation, curvature and input solution are the same for every step.
        const Zonotope &U = *problem.input_set;
        if (const auto *a = std::get_if<alg::Standard>(&alg)) {
            const Step s = aux_step(sys, a->time_step, a->taylor_terms, t_final);
            const InputSolution in = sys.input_solution(U, a->time_step, a->taylor_terms);
            return priv_reach_standard(X0, s.e_adt, s.F, in, s.steps, a->zonotope_order);
        }
        const auto &a = std::get<alg::WrappingFree>(alg);
        const Step s = aux_step(sys, a.time_step, a.taylor_terms, t_final);
        const InputSolution in = sys.input_solution(U, a.time_step, a.taylor_terms);
        return priv_reach_wrappingfree(X0, s.e_adt, s.F, in, s.steps);
    }
    if (const auto *a = std::get_if<alg::Standard>(&alg)) {
        const Step s = aux_step(sys, a->time_step, a->taylor_terms, t_final);
        return priv_reach_standard(X0, s.e_adt, s.F, s.steps);
    }
    const auto &a = std::get<alg::WrappingFree>(alg);
    const Step s = aux_step(sys, a.time_step, a.taylor_terms, t_final);
    return priv_reach_wrappingfree(X0, s.e_adt, s.F, s.steps);
}

/// The Krylov steps (of a checked single system and initial set), each time-interval set handed
/// to on_time_interval when given (then nothing is stored).
ReachSet<> aux_reach_krylov(const LinearSys &sys, const ReachProblem<> &problem,
                            const alg::Krylov &alg,
                            const std::function<void(const Zonotope &)> &on_time_interval) {
    ReachSet<> R = priv_reach_krylov(sys, *problem.initial_set, problem.input_set, alg,
                                     problem.t_final, on_time_interval);
    R.time_step = alg.time_step;
    return R;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::reach are wrong.
void aux_check_inputs(const LinearSys &self, const ReachProblem<> &problem,
                      const alg::LinearReach &alg) {
    self.validate(problem);
    validate_options(alg);
    if (const auto *a = std::get_if<alg::Decomposition>(&alg)) {
        if (!(a->partition.back()[1] == self.dim() - 1)) {
            CORA_FAIL(Error::wrong_value, "reach: the partition must end at the last state " +
                                              std::to_string(self.dim() - 1) + ", got " +
                                              std::to_string(a->partition.back()[1]));
        }
    }
}

/// Raises if the inputs of LinearSys::reach are wrong.
void aux_check_inputs(const LinearSys &self, const ReachProblem<> &problem, const alg::Krylov &alg,
                      const std::shared_ptr<const SparseMatrix> &A_sparse, const Tensor &A) {
    self.validate(problem);
    validate_options(alg);
    if (!(problem.initial_set->center().ndim() == 1 && (A_sparse || A.ndim() == 2))) {
        CORA_FAIL(Error::not_supported,
                  std::string("reach: alg::Krylov takes a single system and initial set"));
    }
}

/// Raises if the inputs of LinearSys::reach with an algorithm of one's own are wrong.
void aux_check_inputs(const LinearSys &self, const ReachProblem<> &problem,
                      const alg::CustomOf<ReachSet<>, LinearSys, ReachProblem<>> &alg) {
    self.validate(problem);
    validate_options(alg);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearSys::reach(const ReachProblem<> &problem, const alg::LinearReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the sets of the algorithm
    ReachSet<> R = aux_reach(*this, problem, alg);
    // 2. the step size
    R.time_step = std::visit([](const auto &a) { return a.time_step; }, alg);
    // 3. the reachable sets
    return R;
}


// Krylov ------------------------------------------------------------------------------------------

ReachSet<> LinearSys::reach(const ReachProblem<> &problem, const alg::Krylov &alg) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(*this, problem, alg, A_sparse_, A_);
    }
    // 1. the Krylov steps, every set kept
    return aux_reach_krylov(*this, problem, alg, nullptr);
}

ReachSet<> LinearSys::reach(const ReachProblem<> &problem, const alg::Krylov &alg,
                            const std::function<void(const Zonotope &)> &on_time_interval) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(*this, problem, alg, A_sparse_, A_);
    }
    // 1. the Krylov steps, every set handed on
    return aux_reach_krylov(*this, problem, alg, on_time_interval);
}


// An algorithm of one's own -----------------------------------------------------------------------

ReachSet<> LinearSys::reach(const ReachProblem<> &problem,
                            const alg::CustomOf<ReachSet<>, LinearSys, ReachProblem<>> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the reachable sets, computed by the algorithm of the user
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
