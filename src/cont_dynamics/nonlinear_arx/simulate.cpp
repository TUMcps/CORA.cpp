// simulate - runs of a nonlinear ARX model
//
// From the first p outputs of every run, y(k) = f(window, u(k-p..k)) for k >= p, all runs at once;
// the window of the last p outputs moves by one output per step.
//
// Raises Error::wrong_value if t_final is not a multiple of the sampling time or the horizon holds
// fewer than p outputs; Error::not_supported if u is given for a model without inputs.
//
// Syntax:
//           traj = sys.simulate(y0, t_final);
//           traj = sys.simulate(y0, t_final, u);
//
// Inputs:
//           sys - a nonlinear ARX model of order p with q outputs and m inputs
//           y0 - the first p outputs: M runs (M, p, q) or one run (p, q)
//           t_final - the time horizon, a multiple of the sampling time; at least p time points
//           u - the inputs: one for all time points (m), one per time point (K, m) or per run (M,
//             K, m); optional, none for a model without inputs
//
// Outputs:
//           traj - the runs: the inputs u (M, K, m) and the outputs y (M, 1, K, q), K time points
//
// See also: general_output_model, reach

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The outputs of the time points of all runs: the given first p, then each from the window of the
/// last p outputs and the inputs through the dynamics.
std::vector<Tensor> aux_outputs(const NonlinearARX &self, const Tensor &Y0,
                                const std::optional<Tensor> &U, int64_t K) {
    const int64_t M = Y0.shape()[0], p = self.order(), q = self.output_dim();
    std::vector<Tensor> ys;
    ys.reserve(std::size_t(K));
    for (int64_t k = 0; k < p; ++k) {
        ys.push_back(Y0.slice(1, k, k + 1).squeeze(1));
    }
    Tensor window = Y0.reshape(Shape{M, p * q});
    for (int64_t k = p; k < K; ++k) {
        const Tensor y = self.next_output(
            window, U ? std::optional<Tensor>(priv_arx_window(*U, k, p)) : std::nullopt);
        ys.push_back(y);
        window = Tensor::concat({window.slice(1, q, p * q), y}, 1);
    }
    return ys;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearARX::simulate are wrong.
void aux_check_inputs(int64_t K, int64_t p, const std::optional<Tensor> &u, int64_t m) {
    if (!(K >= p)) {
        CORA_FAIL(Error::wrong_value,
                  "simulate: the horizon must hold the " + std::to_string(p) + " given outputs");
    }
    if (!(!u || m > 0)) {
        CORA_FAIL(Error::not_supported, std::string("simulate: the model has no inputs"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NonlinearARX::simulate(const Tensor &y0, double t_final,
                                  const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(priv_steps(time_step(), t_final, "simulate") + 1, p_, u, m_);
    }

    // 1. the sizes: order, outputs, inputs
    const int64_t p = p_, q = output_dim(), m = m_;
    // 2. the number of time points
    const int64_t K = priv_steps(time_step(), t_final, "simulate") + 1;
    // 3. the initial window of outputs of every run
    const Tensor Y0 = priv_arx_initial(y0, p, q);
    // 4. the inputs of every run
    const std::optional<Tensor> U =
        m > 0 ? std::optional<Tensor>(priv_arx_inputs(u, Y0, Y0.shape()[0], K, m, false))
              : std::nullopt;
    // 5. the outputs of the time points: the recursion
    const std::vector<Tensor> ys = aux_outputs(*this, Y0, U, K);
    // 6. the trajectory of the outputs
    return Trajectory(U, std::nullopt, Tensor::stack(ys, 1).expand_dims(1), {}, time_step());
}


// The problem of every system ---------------------------------------------------------------------

Trajectory NonlinearARX::simulate_impl(const SimulationProblem &problem) const {
    // 1. the input of the problem, as the signal simulate reads
    const std::optional<Tensor> u = priv_simulation_input(problem, time_step());
    // 2. the runs from the windows
    return simulate(problem.initial_state, problem.t_final, u);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
