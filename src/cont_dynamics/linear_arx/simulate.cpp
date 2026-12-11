// simulate - runs of a linear ARX model from its first outputs
//
//           y(k) = sum_{i=1}^{p} A_i y(k-i) + sum_{i=0}^{p} B_i u(k-i)   for k >= p
//
// From the first p outputs of every run, the window of the last p outputs (oldest first) times the
// matrices of the lags side by side gives each next output; all runs go at once. The inputs are one
// per time point, or one per step if B_0 = 0, then the last output reads no input. Raises
// Error::wrong_value if the horizon does not hold the p given outputs.
//
// Syntax:
//           Trajectory T = sys.simulate(y0, t_final);
//           Trajectory T = sys.simulate(y0, t_final, u);
//
// Inputs:
//           sys - a linear ARX model of order p
//           y0 - the first p outputs of M runs (M, p, q), or of one run (p, q)
//           t_final - the time horizon, a multiple of the sampling time, at least (p - 1) sampling
//             times
//           u - the inputs: one vector (m), (K, m) or (M, K, m); optional, default: none
//
// Outputs:
//           T - the runs at the times k dt, k = 0..K - 1, with the inputs u (M, K, m) and the
//             outputs y (M, 1, K, q)
//
// See also: general_output_model, reach

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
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

/// The outputs of the time points of M runs: the given first p, then each from the window of the
/// last p outputs and the inputs, with the matrices of the lags side by side.
std::vector<Tensor> aux_outputs(const Tensor &Y0, const Tensor &U, const Tensor &A_bar,
                                const Tensor &B_bar, int64_t K) {
    const int64_t M = Y0.shape()[0], p = A_bar.shape()[0], q = A_bar.shape()[1];
    const int64_t m = B_bar.shape()[2];
    // the matrices of the lags oldest first, side by side: (q, p q) and (q, (p + 1) m)
    const Tensor A = A_bar.flip(0).permute_dims({1, 0, 2}).reshape(Shape{q, p * q});
    const Tensor B = B_bar.flip(0).permute_dims({1, 0, 2}).reshape(Shape{q, (p + 1) * m});
    std::vector<Tensor> ys;
    ys.reserve(std::size_t(K));
    for (int64_t k = 0; k < p; ++k) {
        ys.push_back(Y0.slice(1, k, k + 1).squeeze(1));
    }
    Tensor window = Y0.reshape(Shape{M, p * q});
    for (int64_t k = p; k < K; ++k) {
        const Tensor y = window.matmul(A.matrix_transpose()) +
                         priv_arx_window(U, k, p).matmul(B.matrix_transpose());
        ys.push_back(y);
        window = Tensor::concat({window.slice(1, q, p * q), y}, 1);
    }
    return ys;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearARX::simulate are wrong.
void aux_check_inputs(int64_t K, int64_t p) {
    if (!(K >= p)) {
        CORA_FAIL(Error::wrong_value,
                  "simulate: the horizon must hold the " + std::to_string(p) + " given outputs");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory LinearARX::simulate(const Tensor &y0, double t_final,
                               const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(priv_steps(time_step(), t_final, "simulate") + 1, order());
    }

    // 1. the sizes: order, outputs, inputs
    const int64_t p = order(), q = output_dim(), m = input_dim();
    // 2. the number of time points
    const int64_t K = priv_steps(time_step(), t_final, "simulate") + 1;
    // 3. the initial window of outputs
    const Tensor Y0 = priv_arx_initial(y0, p, q);
    // 4. the number of runs
    const int64_t M = Y0.shape()[0];
    // 5. the inputs of the time points: one per step only if B_0 = 0
    const bool last_free = B_bar_.slice(0, 0, 1).abs().max().item() == 0;
    // 6. the inputs
    const Tensor U = priv_arx_inputs(u, A_bar_, M, K, m, last_free);
    // 7. the outputs of the time points
    const std::vector<Tensor> ys = aux_outputs(Y0, U, A_bar_, B_bar_, K);
    // 8. the trajectory of the outputs
    return Trajectory(U, std::nullopt, Tensor::stack(ys, 1).expand_dims(1), {}, time_step());
}


// The problem of every system ---------------------------------------------------------------------

Trajectory LinearARX::simulate_impl(const SimulationProblem &problem) const {
    // 1. the input of the problem, as the signal simulate reads
    const std::optional<Tensor> u = priv_simulation_input(problem, time_step());
    // 2. the runs from the windows
    return simulate(problem.initial_state, problem.t_final, u);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
