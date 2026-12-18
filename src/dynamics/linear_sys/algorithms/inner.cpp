// inner - the algorithm "inner" of LinearSys::reach
//
// With the constant-input matrix T = int_0^dt e^{A s} ds, read from the exponential of [A I; 0 0],
// every step is X_{k+1} = e^{A dt} X_k + T B U, followed by the reduction from inside to
// zonotope_order generators per dimension. A state of X_{k+1} is the state at (k+1) dt of a
// trajectory whose input is constant over each step, which is one of the trajectories of the
// system; so X_k lies in the reachable set at k dt, and the reduction keeps it so. Without B the
// input set is refused; the outputs are those of C if the system has it. The steps cover
// [0, t_final] in floor(t_final / time_step) steps (up to the step-count tolerance).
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
// Last update:   ---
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
#include "cora/sets/zonotope/zonotope.h"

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

/// The number of steps of 0:dt:t_final.
int64_t aux_steps(const ReachProblem<> &problem, double time_step) {
    return static_cast<int64_t>(std::floor(problem.t_final / time_step + numerics::kStepCount));
}

/// e^{A dt} and T, read from the exponential of [A I; 0 0].
StepMatrices aux_step_matrices(const Tensor &A, double time_step) {
    const int64_t n = A.size(0);
    const Tensor top = Tensor::concat({A, A.eye_like(n)}, 1);
    const Tensor M = Tensor::concat({top, A.zeros_like(Shape{n, 2 * n})}, 0);
    const Tensor E = (M * time_step).expm().slice(0, 0, n);
    return {E.slice(1, 0, n), E.slice(1, n, 2 * n)};
}

/// The sets at the step times: each is the one before mapped by e^{A dt}, plus T B U, reduced.
ReachSet<> aux_time_points(const ReachProblem<> &problem, const Inner &alg, const StepMatrices &M,
                           const std::optional<Zonotope> &TBU) {
    ReachSet<> R;
    R.time_step = alg.time_step;
    Zonotope X = *problem.initial_set;
    R.time_point.push_back(X);
    for (int64_t k = 0; k < aux_steps(problem, alg.time_step); ++k) {
        X = X.linear_map(M.e_at);
        if (TBU) {
            X = X.plus(*TBU);
        }
        X = X.reduce_under_approx(alg.reduction_technique, alg.zonotope_order);
        R.time_point.push_back(X);
    }
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void Inner::check(const LinearSys &, const ReachProblem<> &problem) const {
    // 1. the horizon holds a step
    if (!(problem.t_final >= time_step)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be at least one time_step, got " + std::to_string(problem.t_final));
    }
}

ReachSet<> Inner::run(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the matrices of one step
    const StepMatrices M = aux_step_matrices(sys.A(), time_step);
    // 2. the input of each step, T B U (none without an input set)
    const std::optional<Zonotope> TBU =
        problem.input_set
            ? std::optional<Zonotope>(problem.input_set->linear_map(M.T.matmul(*sys.B())))
            : std::nullopt;
    // 3. the sets at the step times
    const ReachSet<> R = aux_time_points(problem, *this, M, TBU);
    // 4. the outputs
    return sys.output_set(R);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
