// reach - the reachable sets of x' = A x (+ B u), as CORA's linearSys.reach
//
// input_set is a zonotope of u(t) in R^m; none means no input. alg::Standard has the options
// time_step, taylor_terms and zonotope_order; alg::WrappingFree time_step and taylor_terms;
// alg::FromStart those of Standard; alg::Decomposition those and the partition of the state.
// alg::Krylov (CORA's linAlg 'krylov') returns the output sets C x, as CORA's reach does, since
// it never forms a set of the state; a sparse A is used through its products only.
// time_point[k] is the set at k*time_step.
//
// Syntax:
//           R = sys.reach(problem, alg);
//           R = sys.reach({.initial_set = X0, .t_final = 2}, alg::Standard{.time_step = 0.1});
//           R = sys.reach(problem, alg, on_time_interval);
//
// Inputs:
//           problem - initial_set (zonotope), input_set (zonotope of u(t), needs B), t_final
//           alg - alg::Standard, alg::WrappingFree, alg::FromStart, alg::Decomposition, alg::Krylov
//           on_time_interval - a callback
//
// Outputs:
//           R - time_interval[k] encloses the states over [k*time_step, (k+1)*time_step]
//
// See also: output_set, simulate, correction_matrix_state, private/priv_reach_standard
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
// Last update:   02-December-2026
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
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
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
    std::visit([](const auto &a) { a.validate(); }, alg);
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
    alg.validate();
    if (!(problem.initial_set->center().ndim() == 1 && (A_sparse || A.ndim() == 2))) {
        CORA_FAIL(Error::not_supported,
                  std::string("reach: alg::Krylov takes a single system and initial set"));
    }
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

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
