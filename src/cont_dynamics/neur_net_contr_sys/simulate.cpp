// simulate - runs of a neural network controlled system
//
// Per control period the network is evaluated at the state at the start of the period, and the
// plant runs with that output held constant (and the external input of the run); the plant is
// integrated by its fixed-step Runge-Kutta method, sampled every time_step, the last step of a
// period shortened.
//
// Raises Error::dimension_mismatch if the start points are no matrix (N, n) or u has another shape
// or is missing or given against e; Error::wrong_value if t_final or time_step is not positive.
//
// Syntax:
//           traj = sys.simulate(x0, u, t_final, time_step);
//
// Inputs:
//           sys - a plant with n states controlled by a neural network, with e external inputs
//           x0 - the start points (N, n)
//           u - the external input per run (N, e), or one for all runs (e); none exactly if e is 0
//           t_final - the time horizon, positive and finite
//           time_step - the sampling step, positive
//
// Outputs:
//           traj - one trajectory per start point, with the states (N, n) at the sample times
//
// See also: simulate_random, reach

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/neur_net_contr_sys/private/priv_time_grid.h"
#include "cora/cont_dynamics/algorithms/runge_kutta4.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::nn;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One control period from x: the network output at its start, held with the external input,
/// then the plant over the substeps of the period (the last may be shorter); the end points of the
/// substeps are appended to the points and the times. Returns the state at the end.
Tensor aux_period(const NonlinearSys &plant, const NeuralNetwork &nn, const Tensor &x,
                  const std::optional<Tensor> &u, int64_t n_ext, double start, double end,
                  double time_step, std::vector<Tensor> &points, std::vector<double> &times) {
    // the network output of the start of the period, held, and the external input
    Tensor input = nn.evaluate(x); // the states (N, n)
    if (u) {
        input = Tensor::concat({input, u->broadcast_to({x.shape()[0], n_ext})}, -1);
    }
    const std::vector<double> inner = priv_time_grid(start, end, time_step);
    Tensor state = x;
    for (std::size_t i = 0; i + 1 < inner.size(); ++i) {
        const double h = inner[i + 1] - inner[i];
        const Trajectory step =
            plant.simulate({.initial_state = state, .input = input, .t_final = h},
                           alg::RungeKutta4{.time_step = h});
        state = step.points_at(step.num_steps() - 1);
        points.push_back(state);
        times.push_back(inner[i + 1]);
    }
    return state;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeurNetContrSys::simulate are wrong.
void aux_check_inputs(const NeurNetContrSys &self, const Tensor &x0, double t_final,
                      double time_step, const std::optional<Tensor> &u) {
    const int64_t n_ext = self.num_external_inputs();
    if (!(x0.defined() && x0.shape().size() == 2 && x0.shape()[1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "simulate: the start points must be rows (N, " +
                                                 std::to_string(self.dim()) + ")");
    }
    if (!(t_final > 0 && t_final < 1e300 && time_step > 0)) {
        CORA_FAIL(Error::wrong_value, "simulate: t_final and time_step must be positive, got " +
                                          std::to_string(t_final) + " and " +
                                          std::to_string(time_step));
    }
    if (!(bool(u) == (n_ext > 0) &&
          (!u || (u->defined() && ((u->shape().size() == 1 && u->shape()[0] == n_ext) ||
                                   (u->shape().size() == 2 && u->shape()[1] == n_ext &&
                                    (u->shape()[0] == 1 || u->shape()[0] == x0.shape()[0]))))))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: the external input must be rows (N, " + std::to_string(n_ext) +
                      ") or one vector, exactly when the system " + "has external inputs");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NeurNetContrSys::simulate(const Tensor &x0, const std::optional<Tensor> &u,
                                     double t_final, double time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x0, t_final, time_step, u);
    }

    // 1. the points at the sample times, from the start points
    std::vector<Tensor> points{x0};
    // 2. the sample times
    std::vector<double> times{0.0};
    // 3. the current states
    Tensor x = x0;
    // 4. the control periods, the last cut to the horizon
    const std::vector<double> periods = priv_time_grid(0.0, t_final, dt_);
    // 5. each period: the output of the network is held, and the plant runs on the sampling
    for (std::size_t p = 0; p + 1 < periods.size(); ++p) {
        x = aux_period(plant_, nn_, x, u, num_external_inputs(), periods[p], periods[p + 1],
                       time_step, points, times);
    }
    // 6. the points as a trajectory
    return Trajectory::from_points(points, std::move(times));
}


// The problem of every system ---------------------------------------------------------------------

Trajectory NeurNetContrSys::simulate_impl(const SimulationProblem &problem) const {
    // 1. the discrete-time fields have no meaning for a plant in continuous time
    if (problem.input_signal || problem.with_output) {
        CORA_FAIL(
            Error::not_supported,
            std::string("simulate: input_signal and with_output are for discrete-time systems"));
    }
    // 2. the runs, sampled every control period
    return simulate(problem.initial_state, problem.input, problem.t_final, dt_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
