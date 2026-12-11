// simulate - trajectories of a discrete-time nonlinear system from given start points
//
// Evaluates x(k+1) = f(x(k), u(k)) for all start points at once, for k = 0 to the number of steps
// that fit into t_final. The input is constant, or one per step in input_signal (one more if the
// outputs are asked, since y(k) reads u(k)); without an input the input is 0.
//
// Raises Error::dimension_mismatch if the start points are no matrix (N, n) or input_signal has
// another length than the steps (plus one with outputs); Error::not_supported if the system has no
// inputs but an input is given; Error::wrong_value if input and input_signal are both given,
// t_final is not positive and finite, or t_final is not a multiple of the sampling time.
//
// Syntax:
//           traj = sys.simulate(problem);
//
// Inputs:
//           sys - a discrete-time nonlinear system with n states and m inputs
//           problem - the simulation problem: initial_state is the start points (N, n); input is a
//             constant input (m) or one per start point (N, m); input_signal is one input per step
//             instead; with_output asks for the outputs y(k) too; t_final is the time horizon, a
//             multiple of the sampling time
//
// Outputs:
//           traj - one trajectory per start point, with the states at the times k dt, and the
//             outputs if asked
//
// See also: reach

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The number of steps: the final time is a multiple of the sampling time.
int aux_steps(const SimulationProblem &problem, double time_step) {
    return static_cast<int>(std::floor(problem.t_final / time_step + numerics::kStepCount));
}

/// The states (and outputs) of the run from every start point, step by step.
std::pair<std::vector<Tensor>, std::vector<Tensor>>
aux_run(const NonlinearSysDT &self, const SimulationProblem &problem, int steps) {
    const Tensor &x0 = problem.initial_state;
    const int64_t m = self.input_dim();
    // the input at step k: the signal's, the constant one, or 0
    const auto input_at = [&](int k) -> std::optional<Tensor> {
        if (m == 0) {
            return std::nullopt;
        }
        if (problem.input_signal) {
            return (*problem.input_signal)[std::size_t(k)];
        }
        if (problem.input) {
            return problem.input;
        }
        return x0.zeros_like({m});
    };
    std::vector<Tensor> xs, ys;
    Tensor x = x0;
    xs.push_back(x);
    if (problem.with_output) {
        ys.push_back(self.output(x, input_at(0)));
    }
    for (int k = 0; k < steps; ++k) {
        x = self.next_state(x, input_at(k));
        xs.push_back(x);
        if (problem.with_output) {
            ys.push_back(self.output(x, input_at(k + 1)));
        }
    }
    return {xs, ys};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSysDT::simulate are wrong.
void aux_check_steps(int steps, double time_step, const SimulationProblem &problem) {
    if (!(std::abs(steps * time_step - problem.t_final) <= numerics::kStepCount * time_step)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate: the final time has to be a multiple of the "
                              "sampling time"));
    }
    const std::size_t needed = std::size_t(steps) + (problem.with_output ? 1 : 0);
    if (!(!problem.input_signal || problem.input_signal->size() == needed)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: input_signal must hold one input per " +
                      std::string(problem.with_output ? "time point" : "step") + " (" +
                      std::to_string(needed) + ")");
    }
}

/// Raises if the inputs of NonlinearSysDT::simulate are wrong.
void aux_check_inputs(const NonlinearSysDT &self, const Tensor &x0, int64_t m,
                      const SimulationProblem &problem, double time_step) {
    if (!(x0.defined() && x0.shape().size() == 2 && x0.shape()[1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "simulate: the start points must be rows (N, " +
                                                 std::to_string(self.dim()) + ")");
    }
    if (!(m > 0 || (!problem.input && !problem.input_signal))) {
        CORA_FAIL(Error::not_supported,
                  std::string("simulate: the system has no inputs; leave input empty"));
    }
    if (!(!(problem.input && problem.input_signal))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate: give input or input_signal, not both"));
    }
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value, "simulate: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
    }
    aux_check_steps(aux_steps(problem, time_step), time_step, problem);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NonlinearSysDT::simulate(const SimulationProblem &problem) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem.initial_state, input_dim(), problem, time_step());
    }

    // 1. the number of steps
    const int steps = aux_steps(problem, time_step());
    // 2. the states (and outputs) of the run from every start point
    const auto [xs, ys] = aux_run(*this, problem, steps);
    // 3. the trajectory of the points
    return Trajectory::from_points(xs, {}, time_step(), ys);
}


// The problem of every system ---------------------------------------------------------------------

Trajectory NonlinearSysDT::simulate_impl(const SimulationProblem &problem) const {
    // 1. the checked simulation of the class
    return simulate(problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
