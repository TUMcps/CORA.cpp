// simulate - trajectories of a nonlinear system from given start points
//
// Integrates x' = f(x, u) from each start point by the classical Runge-Kutta method, with a
// constant input per trajectory. With a sampling step, every interval of time_step is cut into
// steps of at most max_step and only its end points are returned; without one (dense output, as
// ode45 of MATLAB returns) the trajectory holds every integration step, equal steps of at most
// max_step that end at t_final.
//
// Raises Error::not_supported if the start points are no matrix (N, n) (batches are not supported),
// the system has no inputs but an input is given, or the problem sets input_signal or with_output
// (those are for discrete-time systems); Error::dimension_mismatch if the input has another shape;
// Error::wrong_value if t_final is not positive and finite or an option is out of range.
//
// Syntax:
//           traj = sys.simulate(problem, alg);
//           traj = sys.simulate(problem, custom);
//           traj = sys.simulate(problem, name);
//           traj = sys.simulate(problem, name, options);
//
// Inputs:
//           sys - a nonlinear system with n states and m inputs
//           problem - the simulation problem: initial_state is the start points (N, n); input is a
//             constant input per trajectory (N, m) or one for all (m), none for a system without
//             inputs; t_final is the time horizon, positive and finite
//           alg - alg::RungeKutta4: time_step is the sampling step, default 0: every integration
//             step; max_step the largest integration step, default 1e-3
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           traj - one trajectory per start point, with the states (N, n) at the times k dt, k =
//             0..K, for dt = time_step and K the number of steps that cover t_final; without
//             time_step, dt is the integration step and K dt = t_final
//
// See also: simulate_random, reach

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinearSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/nonlinear_simulate.h"
#include "cora/cont_dynamics/algorithms/runge_kutta4.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One step of size h of the classical Runge-Kutta method for the slope f, for all columns of x.
template <class Slope>
Tensor aux_runge_kutta(const Slope &f, const Tensor &x, double h) {
    const Tensor k1 = f(x);
    const Tensor k2 = f(x + k1 * (h / 2));
    const Tensor k3 = f(x + k2 * (h / 2));
    const Tensor k4 = f(x + k3 * h);
    return x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h / 6);
}


// Checks ------------------------------------------------------------------------------------------

/// The points of Runge-Kutta steps of the grid, each output step in its substeps: the columns x0
/// (n, N) at every output point, as rows.
template <class Slope>
std::vector<Tensor> aux_runge_kutta_rows(const Slope &slope, const Tensor &x0,
                                         const SimulationGrid &grid) {
    std::vector<Tensor> trajectory{x0.matrix_transpose()};
    Tensor x = x0;
    for (int k = 0; k < grid.steps; ++k) {
        for (int s = 0; s < grid.substeps; ++s) {
            x = aux_runge_kutta(slope, x, grid.h);
        }
        trajectory.push_back(x.matrix_transpose());
    }
    return trajectory;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::simulate are wrong.
template <class Alg>
void aux_check_inputs(const SimulationProblem &problem, int64_t n, int64_t m, const Alg &alg) {
    // the other discrete-time fields have no meaning for a flow
    if (!(!problem.input_signal && !problem.with_output)) {
        CORA_FAIL(
            Error::not_supported,
            std::string("simulate: input_signal and with_output are for discrete-time systems"));
    }
    // rows of start points of the system's dimension
    const Tensor &points = problem.initial_state;
    if (!(points.defined() && points.shape().size() == 2 && points.shape()[1] == n)) {
        CORA_FAIL(Error::not_supported,
                  "simulate: the start points of a nonlinear system are rows (N, " +
                      std::to_string(n) + "); batches are not supported");
    }
    // an input only for a system with inputs: N rows or one vector
    const std::optional<Tensor> &input = problem.input;
    if (!(m > 0 || !input)) {
        CORA_FAIL(Error::not_supported,
                  std::string("simulate: the system has no inputs; leave input empty"));
    }
    if (!(m == 0 || (input && input->defined() &&
                     ((input->shape().size() == 1 && input->shape()[0] == m) ||
                      (input->shape().size() == 2 && input->shape()[1] == m &&
                       (input->shape()[0] == 1 || input->shape()[0] == points.shape()[0])))))) {
        CORA_FAIL(Error::dimension_mismatch, "simulate: the input must be rows (N, " +
                                                 std::to_string(m) + ") or one vector (" +
                                                 std::to_string(m) + ")");
    }
    // a positive, finite horizon, and the options
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value, "simulate: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
    }
    validate_options(alg);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The simulation ----------------------------------------------------------------------------------

std::vector<Tensor> NonlinearSys::simulate_points(const SimulationProblem &problem,
                                                  const alg::NonlinearSimulate &alg) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(problem, n_, m_, alg);
    }

    // 1. the recursion runs on the columns of CORA
    const Tensor x0 = problem.initial_state.matrix_transpose();
    // 2. the input as columns: one per trajectory or one for all
    const std::optional<Tensor> u =
        !problem.input ? std::nullopt
                       : std::optional<Tensor>(problem.input->shape().size() == 1
                                                   ? problem.input->expand_dims(-1)
                                                   : problem.input->matrix_transpose());
    // 3. the options
    const alg::RungeKutta4 &options = std::get<alg::RungeKutta4>(alg);
    // 4. the grid: the sampling steps, or every integration step without a sampling step
    const SimulationGrid grid =
        priv_simulation_grid(problem.t_final, options.time_step, options.max_step);
    // 5. the points per time point, in rows
    return aux_runge_kutta_rows([&](const Tensor &x) { return dynamics_columns(x, u); }, x0, grid);
}

Trajectory NonlinearSys::simulate(const SimulationProblem &problem,
                                  const alg::NonlinearSimulate &alg) const {
    // check inputs
    InputChecks checks;

    // 1. the points per time point
    const std::vector<Tensor> points = simulate_points(problem, alg);

    // 2. the points as the trajectories
    const alg::RungeKutta4 &options = std::get<alg::RungeKutta4>(alg);
    return Trajectory::from_points(
        points, {},
        priv_simulation_grid(problem.t_final, options.time_step, options.max_step).output_step);
}


// An algorithm of one's own -----------------------------------------------------------------------

Trajectory NonlinearSys::simulate(
    const SimulationProblem &problem,
    const alg::AlgorithmOf<Trajectory, NonlinearSys, SimulationProblem> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, n_, m_, alg);
    }

    // 1. the trajectories, computed by the algorithm of the user
    return alg.run(*this, problem);
}


// The default algorithm ---------------------------------------------------------------------------

Trajectory NonlinearSys::simulate_impl(const SimulationProblem &problem) const {
    // 1. the first algorithm of the list, which is the default
    return simulate(problem, alg::NonlinearSimulate{});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
