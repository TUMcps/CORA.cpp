// simulate - the exact trajectories of x' = A x + B u from points, for a constant input
//
//           x(t) = e^{A t} x0 + (integral_0^t e^{A s} ds) B u
//
// The states at the times k dt, k = 0..K with K = ceil(t_final / time_step), are computed in exact
// arithmetic of the matrix exponential; without a time_step, dt = t_final / K for K =
// ceil(t_final / max_step), so that the trajectory is dense and ends at t_final: e^{A dt} maps one
// time point to the next; with a constant input u the input is a state that stays constant, and
// e^{M dt} with M = [A B; 0 0] maps [x; u]. One trajectory is returned per start point (leading
// dimensions flattened, row-major). Raises Error::not_supported if input_signal or with_output of
// the problem is set; Error::dimension_mismatch if initial_state is not (..., N, n), or input is
// not (N, m) or (m); Error::wrong_value if t_final is not positive and finite, an input is given
// without B, or an option is invalid.
//
// Syntax:
//           Trajectory T = sys.simulate(problem, alg);
//           Trajectory T = sys.simulate(problem, custom);
//           Trajectory T = sys.simulate(problem, name);
//           Trajectory T = sys.simulate(problem, name, options);
//
// Inputs:
//           sys - a linear system (A may be a batch of matrices that broadcasts with the start
//             points)
//           problem - the simulation problem:
//             initial_state - the start points (..., N, n), required
//             input - a constant input per trajectory (N, m), or one input (m) for all (needs B);
//               default: none
//             t_final - the time horizon, positive and finite
//           alg - alg::Exact with its time_step, the sampling step, default 0: every max_step (the
//             dense output, default 1e-3)
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           T - the trajectories, one per start point, with the states at the times k dt, k = 0..K
//
// See also: simulate_random, reach

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/exact.h"
#include "cora/cont_dynamics/algorithms/linear_simulate.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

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

/// With constant inputs, one row per trajectory or one vector for all: the input is a state that
/// stays constant, so its effect is exact in one matrix exponential of M = [A B; 0 0].
std::vector<Tensor> aux_with_input(const Tensor &A, const Tensor &B, const Tensor &x0,
                                   const Tensor &input, double time_step, int steps) {
    // one column per trajectory, or one for all
    const Tensor u = input.shape().size() == 1 ? input.expand_dims(-1) : input.matrix_transpose();
    const int64_t n = A.shape().back(), m = B.shape().back(), N = x0.shape().back();
    const Tensor top = Tensor::concat({A, B}, -1);
    const Tensor zeros = A.zeros_like({m, n + m});
    const Tensor E = (Tensor::concat({top, zeros}, -2) * time_step).expm();
    const Tensor ones = A.ones_like({1, N});
    const Tensor u_n = u.shape().back() == N ? u : u.matmul(ones);
    std::vector<int64_t> state_rows(n);
    for (int64_t i = 0; i < n; ++i) {
        state_rows[i] = i;
    }

    Tensor z = Tensor::concat({x0, u_n}, -2);
    std::vector<Tensor> trajectory;
    for (int k = 0; k <= steps; ++k) {
        trajectory.push_back(z.matrix_transpose().take(state_rows, -1).matrix_transpose());
        z = E.matmul(z);
    }
    return trajectory;
}

/// The trajectory in rows (..., N, n), from the columns of the recursion.
std::vector<Tensor> aux_rows(std::vector<Tensor> columns) {
    for (Tensor &x : columns) {
        x = x.matrix_transpose();
    }
    return columns;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::simulate are wrong.
template <class Alg>
void aux_check_inputs(const LinearSys &self, const SimulationProblem &problem, const Alg &alg) {
    // the other discrete-time fields have no meaning for a flow
    if (!(!problem.input_signal && !problem.with_output)) {
        CORA_FAIL(
            Error::not_supported,
            std::string("simulate: input_signal and with_output are for discrete-time systems"));
    }
    // the start points as rows of the system's dimension
    const Tensor &points = problem.initial_state;
    if (!(points.defined() && points.shape().size() >= 2 && points.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: the initial states must be rows (..., N, " +
                      std::to_string(self.dim()) + "), got the shape " +
                      (points.defined() ? shape_text(points.shape()) : std::string("(none)")));
    }
    // a positive, finite horizon, and the options
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value, "simulate: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
    }
    validate_options(alg);
    // a constant input: B, and one row per trajectory or one vector for all
    if (!problem.input) {
        return;
    }
    const std::optional<Tensor> &B = self.B();
    const Tensor &u = *problem.input;
    const int64_t N = points.shape()[points.shape().size() - 2];
    if (!(B.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate: an input needs B; use LinearSys(A, B)"));
    }
    const int64_t m = B->shape().back();
    if (!(u.defined() && ((u.shape().size() == 1 && u.shape()[0] == m) ||
                          (u.shape().size() == 2 && u.shape()[1] == m &&
                           (u.shape()[0] == N || u.shape()[0] == 1))))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: the input must be (N, m) or (m) with m = " + std::to_string(m) +
                      " and N = " + std::to_string(N) + ", got " +
                      (u.defined() ? shape_text(u.shape()) : std::string("(none)")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The simulation ----------------------------------------------------------------------------------

std::vector<Tensor> LinearSys::simulate_points(const SimulationProblem &problem,
                                               const alg::LinearSimulate &alg) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the recursion runs on the columns (..., n, N) of CORA
    const Tensor x0 = problem.initial_state.matrix_transpose();
    // 2. the grid: the sampling steps, or every max_step without a sampling step
    const alg::Exact &options = std::get<alg::Exact>(alg);
    const SimulationGrid grid =
        priv_simulation_grid(problem.t_final, options.time_step, options.max_step);
    // 3. the points per time point, in columns: with the constant input or without
    const std::vector<Tensor> columns =
        problem.input ? aux_with_input(A(), *B_, x0, *problem.input, grid.output_step, grid.steps)
                      : aux_autonomous(A(), x0, grid.output_step, grid.steps);
    // 4. the points as rows
    return aux_rows(columns);
}

Trajectory LinearSys::simulate(const SimulationProblem &problem,
                               const alg::LinearSimulate &alg) const {
    // check inputs
    InputChecks checks;

    // 1. the points per time point
    const std::vector<Tensor> points = simulate_points(problem, alg);

    // 2. the points as the trajectories
    const alg::Exact &options = std::get<alg::Exact>(alg);
    return Trajectory::from_points(
        points, {},
        priv_simulation_grid(problem.t_final, options.time_step, options.max_step).output_step);
}


// An algorithm of one's own -----------------------------------------------------------------------

Trajectory
LinearSys::simulate(const SimulationProblem &problem,
                    const alg::AlgorithmOf<Trajectory, LinearSys, SimulationProblem> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the trajectories, computed by the algorithm of the user
    return alg.run(*this, problem);
}


// The default algorithm ---------------------------------------------------------------------------

Trajectory LinearSys::simulate_impl(const SimulationProblem &problem) const {
    // 1. the exact solution, which is the default algorithm
    return simulate(problem, alg::LinearSimulate{});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
