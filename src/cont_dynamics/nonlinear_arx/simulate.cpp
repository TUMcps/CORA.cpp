// simulate - runs of a nonlinear ARX model, as CORA's nonlinearARX.simulate
//
// From the first p outputs of every run, y(k) = f(window, u(k-p..k)) for k >= p, all runs at once;
// the window of the last p outputs moves by one output per step.
//
// Syntax:
//           T = sys.simulate(y0, t_final);
//           T = sys.simulate(y0, t_final, u);
//
// Inputs:
//           y0 - the first p outputs (M, p, q), t_final - a multiple of the sampling time
//           u - the inputs: (m), (K, m) or (M, K, m)
//           t_final - a number
//
// Outputs:
//           T - the runs: the inputs u (M, K, m) and the outputs y (M, 1, K, q)
//
// See also: compute_go, reach

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/global/error.h"

#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearARX::simulate are wrong.
void aux_check_inputs(int64_t K, int64_t p, const std::optional<Tensor> &u, int64_t m) {
    if (!(K >= p))
        CORA_FAIL(Error::wrong_value,
                  "simulate: the horizon must hold the " + std::to_string(p) + " given outputs");
    if (!(!u || m > 0))
        CORA_FAIL(Error::not_supported, std::string("simulate: the model has no inputs"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NonlinearARX::simulate(const Tensor &y0, double t_final,
                                  const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;

    const int64_t p = p_, q = output_dim(), m = m_;
    const int64_t K = priv_steps(time_step_, t_final, "simulate") + 1;

    if (checks.on()) aux_check_inputs(K, p, u, m);

    // the first outputs and the inputs of every run, then the recursion
    const Tensor Y0 = priv_arx_initial(y0, p, q);
    const int64_t M = Y0.shape()[0];
    std::optional<Tensor> U;
    if (m > 0) U = priv_arx_inputs(u, Y0, M, K, m, false);
    std::vector<Tensor> ys;
    ys.reserve(std::size_t(K));
    for (int64_t k = 0; k < p; ++k) ys.push_back(Y0.slice(1, k, k + 1).squeeze(1));
    Tensor window = Y0.reshape(Shape{M, p * q});
    for (int64_t k = p; k < K; ++k) {
        const Tensor y = next_output(window, U ? std::optional<Tensor>(priv_arx_window(*U, k, p))
                                               : std::nullopt);
        ys.push_back(y);
        window = Tensor::concat({window.slice(1, q, p * q), y}, 1);
    }
    return Trajectory(U, std::nullopt, Tensor::stack(ys, 1).expand_dims(1), {}, time_step_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
