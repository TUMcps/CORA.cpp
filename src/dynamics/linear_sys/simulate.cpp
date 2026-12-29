// simulate - the exact trajectories of x' = A x + B u + c + E w from points, for constant u and w
//
//           x(t) = e^{A t} x0 + (integral_0^t e^{A s} ds) (B u + c + E w)
//
// The states at the times k dt, k = 0..K with K = ceil(t_final / time_step), are computed in exact
// arithmetic of the matrix exponential; without a time_step, dt = t_final / K for K =
// ceil(t_final / max_step), so that the trajectory is dense and ends at t_final: e^{A dt} maps one
// time point to the next; with a constant input u the input is a state that stays constant, and
// e^{M dt} with M = [A B; 0 0] maps [x; u]; the disturbance and the offset are such inputs too.
// With with_output the outputs y = C x + D u + k + F v follow at each time point. One trajectory is
// returned per start point (leading dimensions flattened, row-major). Raises Error::not_supported
// if input_signal of the problem is set, or for a batch with a disturbance, an offset or outputs;
// Error::dimension_mismatch if initial_state is not (..., N, n), or input, disturbance or noise is
// neither one row per run nor one vector; Error::wrong_value if t_final is not positive and finite,
// a signal is given without its matrix, a noise without with_output, or an option is invalid.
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
//             disturbance - a constant disturbance w, (N, r) or (r) (needs E); default: zero
//             with_output - also the outputs y; default: false
//             noise - a constant noise v of the outputs, (N, s) or (s) (needs F); default: zero
//           alg - alg::Exact with its time_step, the sampling step, default 0: every max_step (the
//             dense output, default 1e-3)
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           T - the trajectories, one per start point, with the states at the times k dt, k = 0..K,
//             and the outputs if asked for
//
// See also: simulate_random, reach

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/exact.h"
#include "cora/dynamics/linear_sys/algorithms/linear_simulate.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_sampled_distance.h"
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
    if (A.ndim() == 2) {
        priv_check_sampled(A, A.zeros_like(Shape{A.size(0), 0}), time_step, e_adt, "simulate");
    }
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
    if (A.ndim() == 2) {
        priv_check_sampled(A, B, time_step, E.slice(0, 0, n), "simulate");
    }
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

/// The outputs C x + D u + k + F v at the points x of every time point, in rows.
std::vector<Tensor> aux_outputs(const LinearSys &sys, const std::vector<Tensor> &points,
                                const SimulationProblem &problem) {
    // the part that stays over the time, one row or a row per run
    const auto row = [](const Tensor &a) { return a.ndim() == 1 ? a.expand_dims(0) : a; };
    Tensor shift = sys.A().zeros_like(Shape{1, sys.output_dim()});
    if (sys.D() && problem.input) {
        shift = shift + row(*problem.input).matmul(sys.D()->matrix_transpose());
    }
    if (sys.k()) {
        shift = shift + *sys.k();
    }
    if (problem.noise) {
        shift = shift + row(*problem.noise).matmul(sys.F()->matrix_transpose());
    }
    std::vector<Tensor> y;
    y.reserve(points.size());
    for (const Tensor &x : points) {
        y.push_back((sys.C() ? x.matmul(sys.C()->matrix_transpose()) : x) + shift);
    }
    return y;
}

/// The trajectory in rows (..., N, n), from the columns of the recursion.
std::vector<Tensor> aux_rows(std::vector<Tensor> columns) {
    for (Tensor &x : columns) {
        x = x.matrix_transpose();
    }
    return columns;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless a constant signal is one vector (m) or a row per run (N, m).
void aux_check_signal(const Tensor &u, int64_t N, int64_t m, const std::string &name,
                      const std::string &size) {
    if (!(u.defined() && ((u.shape().size() == 1 && u.shape()[0] == m) ||
                          (u.shape().size() == 2 && u.shape()[1] == m &&
                           (u.shape()[0] == N || u.shape()[0] == 1))))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the " + name + " must be (N, " + size + ") or (" + size + ") with " + size +
                      " = " + std::to_string(m) + " and N = " + std::to_string(N) + ", got " +
                      (u.defined() ? shape_text(u.shape()) : std::string("(none)")));
    }
}

/// Raises if the disturbance, the noise or the outputs do not fit the system; N runs.
void aux_check_terms(const LinearSys &self, const SimulationProblem &problem, int64_t N) {
    if ((problem.disturbance && !self.E()) || (problem.noise && !self.F())) {
        CORA_FAIL(Error::wrong_value, std::string("a disturbance needs the matrix E, a noise F"));
    }
    if (problem.noise && !problem.with_output) {
        CORA_FAIL(Error::wrong_value,
                  std::string("a noise acts on the outputs; ask for them with with_output"));
    }
    if (problem.disturbance) {
        aux_check_signal(*problem.disturbance, N, self.disturbance_dim(), "disturbance", "r");
    }
    if (problem.noise) {
        aux_check_signal(*problem.noise, N, self.noise_dim(), "noise", "s");
    }
    const bool more = problem.disturbance || problem.with_output || !priv_zero_term(self.c());
    if (more && !(self.A().ndim() == 2 && problem.initial_state.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, "a batch of systems or of start points takes no offset, "
                                        "disturbance or outputs");
    }
}

/// Raises if the inputs of LinearSys::simulate are wrong.
template <class Alg>
void aux_check_inputs(const LinearSys &self, const SimulationProblem &problem, const Alg &alg) {
    // the other discrete-time fields have no meaning for a flow
    if (problem.input_signal) {
        CORA_FAIL(Error::not_supported, std::string("input_signal is for discrete-time systems"));
    }
    // the start points as rows of the system's dimension
    const Tensor &points = problem.initial_state;
    if (!(points.defined() && points.shape().size() >= 2 && points.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the initial states must be rows (..., N, " + std::to_string(self.dim()) +
                      "), got the shape " +
                      (points.defined() ? shape_text(points.shape()) : std::string("(none)")));
    }
    // a positive, finite horizon, and the options
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be positive and finite, got " + std::to_string(problem.t_final));
    }
    validate_options(alg);
    // a constant input: B or D, and one row per trajectory or one vector for all
    const int64_t N = points.shape()[points.shape().size() - 2];
    if (problem.input && self.input_dim() == 0) {
        CORA_FAIL(Error::wrong_value, std::string("an input needs B; use LinearSys(A, B)"));
    }
    if (problem.input) {
        aux_check_signal(*problem.input, N, self.input_dim(), "input", "m");
    }
    // the other terms
    aux_check_terms(self, problem, N);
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

    // 1. the disturbance and the offset as inputs; an input without B enters the output alone
    if (const auto canonical = priv_canonical_problem(*this, problem)) {
        return canonical->sys.simulate_points(canonical->problem, alg);
    }
    // 2. the recursion runs on the columns (..., n, N) of CORA
    const Tensor x0 = problem.initial_state.matrix_transpose();
    // 3. the grid: the sampling steps, or every max_step without a sampling step
    const alg::Exact &options = std::get<alg::Exact>(alg);
    const SimulationGrid grid =
        priv_simulation_grid(problem.t_final, options.time_step, options.max_step);
    // 4. the points per time point, in columns: with the constant input or without
    const std::vector<Tensor> columns =
        problem.input && B_
            ? aux_with_input(A(), *B_, x0, *problem.input, grid.output_step, grid.steps)
            : aux_autonomous(A(), x0, grid.output_step, grid.steps);
    // 5. the points as rows
    return aux_rows(columns);
}

Trajectory LinearSys::simulate(const SimulationProblem &problem,
                               const alg::LinearSimulate &alg) const {
    // check inputs
    InputChecks checks;

    // 1. the points per time point
    const std::vector<Tensor> points = simulate_points(problem, alg);

    // 2. the points as the trajectories, with the outputs if asked for
    const alg::Exact &options = std::get<alg::Exact>(alg);
    return Trajectory::from_points(
        points, {},
        priv_simulation_grid(problem.t_final, options.time_step, options.max_step).output_step,
        problem.with_output ? aux_outputs(*this, points, problem) : std::vector<Tensor>());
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

    // 1. an algorithm of one's own gives the states
    if (problem.with_output) {
        CORA_FAIL(Error::not_supported, "with_output is for the built-in algorithm");
    }
    // 2. the disturbance and the offset as inputs
    const auto canonical = priv_canonical_problem(*this, problem);
    // 3. the trajectories, computed by the algorithm of the user
    return canonical ? alg.run(canonical->sys, canonical->problem) : alg.run(*this, problem);
}


// The default algorithm ---------------------------------------------------------------------------

Trajectory LinearSys::simulate_impl(const SimulationProblem &problem) const {
    // 1. the exact solution, which is the default algorithm
    return simulate(problem, alg::LinearSimulate{});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
