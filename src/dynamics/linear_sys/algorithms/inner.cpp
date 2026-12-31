// inner - the algorithm "inner" of LinearSys::reach
//
// With the constant-input matrix T = int_0^dt e^{A s} ds, read from the exponential of [A I; 0 0],
// every step is X_{k+1} = e^{A dt} X_k + T B U, followed by the reduction from inside to
// zonotope_order generators per dimension. A state of X_{k+1} is the state at (k+1) dt of a
// trajectory whose input is constant over each step, which is one of the trajectories of the
// system; so X_k lies in the reachable set at k dt, and the reduction keeps it so. Without B the
// input set is refused; the outputs are those of C if the system has it. The last
// step ends at t_final, which is a multiple of time_step (Error::wrong_value else).
//
// Syntax:
//           ReachSet<> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a linear system
//           problem - initial_set, input_set (needs B) and t_final
//
// Outputs:
//           R.time_point - the inner approximation at 0, dt, 2 dt, ... (the outputs C x if C)
//           R.time_step - the step size dt
//
// Guarantee: inner
//
// See also: inner.h, LinearSys::reach, Zonotope::reduce_under_approx

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/reachInner.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/inner.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_sampled_distance.h"
#include "global/horizon_step.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The matrices of one step: e^{A dt} and T = int_0^dt e^{A s} ds.
struct StepMatrices {
    Tensor e_at; ///< e^{A dt}
    Tensor T;    ///< the integral of e^{A s} over a step
};

/// The number of steps of dt in t_final, which is a multiple of dt (check).
int64_t aux_steps(const ReachProblem<> &problem, double time_step) {
    return static_cast<int64_t>(std::floor(problem.t_final / time_step + numerics::kStepCount));
}

/// e^{A dt} and T, read from the exponential of [A I; 0 0].
StepMatrices aux_step_matrices(const Tensor &A, double time_step) {
    const int64_t n = A.size(0);
    const Tensor top = Tensor::concat({A, A.eye_like(n)}, 1);
    const Tensor M = Tensor::concat({top, A.zeros_like(Shape{n, 2 * n})}, 0);
    const Tensor E = (M * time_step).expm().slice(0, 0, n);
    priv_check_sampled(A, A.eye_like(n), time_step, E, "reach_inner");
    return {E.slice(1, 0, n), E.slice(1, n, 2 * n)};
}

/// The sets at the step times: each is the one before mapped by e^{A dt}, plus T B U, reduced.
ReachSet<> aux_time_points(const ReachProblem<> &problem, const Inner &alg, const StepMatrices &M,
                           const std::optional<Zonotope> &TBU) {
    ReachSet<> R;
    R.time_step = alg.time_step;
    R.time_point =
        priv_inner_time_points(*problem.initial_set, M.e_at, TBU, aux_steps(problem, alg.time_step),
                               alg.reduction_technique, alg.zonotope_order);
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void Inner::validate_across() const {
    // 1. the name is one of the table, the library's or an own one
    sets::methods::zonotope_reduce_under_approx().require(reduction_technique);
}

void Inner::check(const LinearSys &, const ReachProblem<> &problem) const {
    // 1. the horizon holds a step
    if (!(problem.t_final >= time_step)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be at least one time_step, got " + std::to_string(problem.t_final));
    }
    // 2. and a whole number of them: a set at a later time says nothing about the horizon
    const double steps = std::round(problem.t_final / time_step);
    // 3. else refused
    if (!(std::abs(problem.t_final / time_step - steps) <= numerics::kStepCount)) {
        CORA_FAIL(Error::wrong_value, "t_final must be a multiple of time_step, got " +
                                          std::to_string(problem.t_final) + " and " +
                                          std::to_string(time_step));
    }
}

ReachSet<> Inner::run(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the terms c and E are inputs here
    priv_require_canonical(sys);
    // 2. the matrices of one step, its size such that the steps reach t_final
    const Inner alg = on_horizon(*this, problem.t_final);
    const StepMatrices M = aux_step_matrices(sys.A(), alg.time_step);
    // 3. the input of each step, T B U (none without an input set)
    const std::optional<Zonotope> TBU =
        problem.input_set
            ? std::optional<Zonotope>(problem.input_set->linear_map(M.T.matmul(*sys.B())))
            : std::nullopt;
    // 4. the sets at the step times
    ReachSet<> R = aux_time_points(problem, alg, M, TBU);
    // 5. an own reduction that they rest on
    if (!sets::methods::zonotope_reduce_under_approx().has_built_in(reduction_technique)) {
        R.trusted = reduction_technique;
    }
    // 6. the outputs: the input and the noise at a time are free of those before
    return sys.output_set(R, problem);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
