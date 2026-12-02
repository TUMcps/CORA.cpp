// simulate - runs of a neural network controlled system, as CORA's neurNetContrSys.simulate
//
// Per control period the network is evaluated at the state of the period's start, and the plant
// runs with that output held constant (and the external input of the run); the solver is the
// plant's fixed-step Runge-Kutta, sampled every time_step, the last step of a period shortened.
//
// Syntax:
//           x = sys.simulate(x0, u, t_final, time_step);
//
// Inputs:
//           x0 - the start points, rows (N, n)
//           u - the external input per run, (N, n_ext) or a vector (n_ext); none without any
//           t_final - the horizon
//           time_step - the sampling
//
// Outputs:
//           x - x[k] holds the N states (N, n) at time[k]
//
// See also: simulate_random, reach

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cora/cont_dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The times t0, t0 + h, ..., t1 with a shorter last step.
std::vector<double> aux_grid(double t0, double t1, double h) {
    const int steps = priv_num_steps(t1 - t0, h);
    std::vector<double> t;
    t.reserve(std::size_t(steps) + 1);
    for (int i = 0; i < steps; ++i) t.push_back(t0 + i * h);
    t.push_back(t1);
    return t;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeurNetContrSys::simulate are wrong.
void aux_check_inputs(const NeurNetContrSys &self, const Tensor &x0, double t_final,
                      double time_step, const std::optional<Tensor> &u, int64_t n_ext) {
    if (!(x0.defined() && x0.shape().size() == 2 && x0.shape()[1] == self.dim()))
        CORA_FAIL(Error::dimension_mismatch, "simulate: the start points must be rows (N, " +
                                                 std::to_string(self.dim()) + ")");
    if (!(t_final > 0 && t_final < 1e300 && time_step > 0))
        CORA_FAIL(Error::wrong_value, "simulate: t_final and time_step must be positive, got " +
                                          std::to_string(t_final) + " and " +
                                          std::to_string(time_step));
    if (!(bool(u) == (n_ext > 0) &&
          (!u || (u->defined() && ((u->shape().size() == 1 && u->shape()[0] == n_ext) ||
                                   (u->shape().size() == 2 && u->shape()[1] == n_ext &&
                                    (u->shape()[0] == 1 || u->shape()[0] == x0.shape()[0])))))))
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: the external input must be rows (N, " + std::to_string(n_ext) +
                      ") or one vector, exactly when the system " + "has external inputs");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NeurNetContrSys::simulate(const Tensor &x0, const std::optional<Tensor> &u,
                                     double t_final, double time_step) const {
    // check inputs
    InputChecks checks;

    // the start points, the horizon and the external input
    const int64_t n_ext = num_external_inputs();

    if (checks.on()) aux_check_inputs(*this, x0, t_final, time_step, u, n_ext);

    // the runs: the output of a period is held, and the period is cut to the sampling
    const int64_t N = x0.shape()[0];
    std::vector<Tensor> points{x0};
    std::vector<double> times{0.0};
    Tensor x = x0;
    const std::vector<double> periods = aux_grid(0.0, t_final, dt_);
    for (std::size_t p = 0; p + 1 < periods.size(); ++p) {
        // the network output of the start of the period, held, and the external input
        Tensor input = nn_.evaluate(x); // the states (N, n)
        if (u) input = Tensor::concat({input, u->broadcast_to({N, n_ext})}, -1);
        const std::vector<double> inner = aux_grid(periods[p], periods[p + 1], time_step);
        for (std::size_t i = 0; i + 1 < inner.size(); ++i) {
            const double h = inner[i + 1] - inner[i];
            const Trajectory step =
                plant_.simulate({.initial_state = x, .input = input, .t_final = h},
                                alg::RungeKutta4{.time_step = h});
            x = step.points_at(step.num_steps() - 1);
            points.push_back(x);
            times.push_back(inner[i + 1]);
        }
    }
    return Trajectory::from_points(points, std::move(times));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
