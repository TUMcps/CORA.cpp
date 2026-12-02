// simulate - trajectories of x' = A x (+ B u), as CORA's linearSys.simulate
//
// input is a constant input per trajectory, rows (..., N, m), or one vector (m) for all. With u the
// states of x' = A x + B u come from e^{M k time_step} [x0; u] with M = [A B; 0 0].
//
// Syntax:
//           x = sys.simulate(problem, alg);
//           x = sys.simulate({.initial_state = x0, .t_final = 2}, alg::Exact{.time_step = 0.1});
//
// Inputs:
//           problem - initial_state (..., N, n), input (needs B), t_final
//           alg - alg::Exact (time_step)
//
// Outputs:
//           x - x[k] holds the N points (..., N, n) at time k*time_step: e^{A k time_step} x0
//
// See also: simulate_random, reach

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// e^{A k dt} x0 for k = 0..steps; the identity map broadcasts x0 to a batch of systems.
std::vector<Tensor> aux_autonomous(const Tensor &A, const Tensor &x0, double time_step, int steps) {
    const Tensor e_adt = (A * time_step).expm();
    Tensor x = A.eye_like().matmul(x0);
    std::vector<Tensor> trajectory{x};
    for (int k = 0; k < steps; ++k) {
        x = e_adt.matmul(x);
        trajectory.push_back(x);
    }
    return trajectory;
}

/// With constant inputs: the input is a state that stays constant, so its effect is exact in
/// one matrix exponential of M = [A B; 0 0].
std::vector<Tensor> aux_with_input(const Tensor &A, const Tensor &B, const Tensor &x0,
                                   const Tensor &u, double time_step, int steps) {
    const int64_t n = A.shape().back(), m = B.shape().back(), N = x0.shape().back();
    const Tensor top = Tensor::concat({A, B}, -1);
    const Tensor zeros = A.zeros_like({m, n + m});
    const Tensor E = (Tensor::concat({top, zeros}, -2) * time_step).expm();
    const Tensor ones = A.ones_like({1, N});
    const Tensor u_n = u.shape().back() == N ? u : u.matmul(ones);
    std::vector<int64_t> state_rows(n);
    for (int64_t i = 0; i < n; ++i) state_rows[i] = i;

    Tensor z = Tensor::concat({x0, u_n}, -2);
    std::vector<Tensor> trajectory;
    for (int k = 0; k <= steps; ++k) {
        trajectory.push_back(z.matrix_transpose().take(state_rows, -1).matrix_transpose());
        z = E.matmul(z);
    }
    return trajectory;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::simulate are wrong.
void aux_check_inputs(const LinearSys &self, const SimulationProblem &problem) {
    // the other discrete-time fields have no meaning for a flow
    if (!(!problem.input_signal && !problem.with_output))
        CORA_FAIL(
            Error::not_supported,
            std::string("simulate: input_signal and with_output are for discrete-time systems"));
    // the start points as rows of the system's dimension
    const Tensor &points = problem.initial_state;
    if (!(points.defined() && points.shape().size() >= 2 && points.shape().back() == self.dim()))
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: the initial states must be rows (..., N, " +
                      std::to_string(self.dim()) + "), got the shape " +
                      (points.defined() ? shape_text(points.shape()) : std::string("(none)")));
}

/// Raises if the inputs of LinearSys::simulate are wrong.
void aux_check_late(const SimulationProblem &problem) {
    if (!(problem.t_final > 0 && problem.t_final < 1e300))
        CORA_FAIL(Error::wrong_value, "simulate: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
}

/// Raises if the inputs of LinearSys::simulate are wrong.
void aux_check_late(const std::optional<Tensor> &B, const Tensor &u, const Tensor &x0) {
    if (!(B.has_value()))
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate: an input needs B; use LinearSys(A, B)"));
    const int64_t m = B->shape().back();
    if (!(u.defined() && ((u.shape().size() == 1 && u.shape()[0] == m) ||
                          (u.shape().size() == 2 && u.shape()[1] == m &&
                           (u.shape()[0] == x0.shape().back() || u.shape()[0] == 1)))))
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: the input must be (N, m) or (m) with m = " + std::to_string(m) +
                      " and N = " + std::to_string(x0.shape().back()) + ", got " +
                      (u.defined() ? shape_text(u.shape()) : std::string("(none)")));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The simulation ----------------------------------------------------------------------------------

std::vector<Tensor> LinearSys::simulate_points(const SimulationProblem &problem,
                                               const alg::LinearSimulate &alg) const {
    // check inputs
    Validation checks;
    if (checks.on()) aux_check_inputs(*this, problem);

    // the start points, the horizon and the algorithm
    const Tensor &points = problem.initial_state;

    // the recursion runs on the columns (..., n, N) of CORA, and gives rows back
    const Tensor x0 = points.matrix_transpose();

    if (checks.on()) aux_check_late(problem);

    if (checks.on()) std::visit([](const auto &a) { a.validate(); }, alg);

    const double time_step = std::get<alg::Exact>(alg).time_step;
    const int steps = priv_num_steps(problem.t_final, time_step);
    const auto rows = [](std::vector<Tensor> columns) {
        for (Tensor &x : columns) x = x.matrix_transpose();
        return columns;
    };
    if (!problem.input) return rows(aux_autonomous(A(), x0, time_step, steps));

    // a constant input: B, and one row per trajectory or one vector for all
    const Tensor &u = *problem.input;

    if (checks.on()) aux_check_late(B_, u, x0);

    // one column per trajectory, or one for all
    const Tensor u_columns = u.shape().size() == 1 ? u.expand_dims(-1) : u.matrix_transpose();
    return rows(aux_with_input(A(), *B_, x0, u_columns, time_step, steps));
}

Trajectory LinearSys::simulate(const SimulationProblem &problem,
                               const alg::LinearSimulate &alg) const {
    // check inputs
    InputChecks checks;

    // 1. the points per time point
    const std::vector<Tensor> points = simulate_points(problem, alg);

    // 2. the points as the trajectories
    return Trajectory::from_points(points, {}, std::get<alg::Exact>(alg).time_step);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
