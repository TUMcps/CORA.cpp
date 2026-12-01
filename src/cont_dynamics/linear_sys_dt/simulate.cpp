// simulate - runs of x(k+1) = A x + B u + c + E w, y = C x + D u + k + F v, as CORA's simulate
//
// All runs at once: the states are rows (M, n), and every step is one product per matrix. The
// input has a value per time point (K = steps + 1) or per step; with K - 1 values the last
// output reads u = 0, which needs D to be absent, as in CORA. Disturbances have one value per
// step, noise one per time point. The result is a Trajectory of the given inputs, the states and
// the outputs, so it is a test suite of one realization per run.
//
// Syntax:
//           T = sys.simulate(x0, t_final);   T = sys.simulate(x0, t_final, u, w, v);
//
// Inputs:
//           x0 - the initial states (M, n), t_final - a multiple of the sampling time
//           u, w, v - the signals: a vector, one row per time point, or (M, ., .)
//
// Outputs:
//           T - u (M, K, m), x (M, 1, K, n) and y (M, 1, K, p) at the times k*dt
//
// See also: reach, compute_go

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/global/error.h"

#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the initial states are no rows of the dimension, or a signal has no matrix to enter
/// by.
void aux_check_inputs(const Tensor &x0, int64_t dim, const std::optional<Tensor> &u,
                      int64_t input_dim, const std::optional<Tensor> &w, bool has_E,
                      const std::optional<Tensor> &v, bool has_F) {
    if (!(x0.defined() && x0.ndim() == 2 && x0.shape()[1] == dim))
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: the initial states must be rows (M, " + std::to_string(dim) + ")");
    if (!(!u || input_dim > 0))
        CORA_FAIL(Error::not_supported, std::string("simulate: the system has no inputs"));
    if (!(!w || has_E))
        CORA_FAIL(Error::not_supported, std::string("simulate: w needs the disturbance matrix E"));
    if (!(!v || has_F))
        CORA_FAIL(Error::not_supported, std::string("simulate: v needs the noise matrix F"));
}

/// Raises if the input has neither K time points nor one per step (without a feedthrough D).
void aux_check_length(int64_t length, int64_t K, int64_t steps, bool has_D) {
    if (!(length == K || (length == steps && !has_D)))
        CORA_FAIL(Error::dimension_mismatch, "simulate: u needs " + std::to_string(K) +
                                                 " time points (" + std::to_string(steps) +
                                                 " without D)");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory LinearSysDT::simulate(const Tensor &x0, double t_final, const std::optional<Tensor> &u,
                                 const std::optional<Tensor> &w,
                                 const std::optional<Tensor> &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on())
        aux_check_inputs(x0, dim(), u, input_dim(), w, E_.has_value(), v, F_.has_value());

    // the steps and the sizes of the signals
    const int64_t steps = priv_steps(*this, t_final, "simulate");
    const int64_t M = x0.shape()[0], K = steps + 1;

    // the input of each time point: one per step gets a zero for the last output
    std::optional<Tensor> uk;
    if (u) {
        const int64_t length = u->ndim() == 1 ? K : u->shape()[u->ndim() - 2];
        if (checks.on()) aux_check_length(length, K, steps, D_.has_value());
        uk = priv_signal(*u, M, length, input_dim(), "u");
        if (length == steps)
            uk = Tensor::concat({*uk, uk->zeros_like(Shape{M, 1, input_dim()})}, 1);
    }

    const std::optional<Tensor> wk =
        w ? std::optional<Tensor>(priv_signal(*w, M, steps, disturbance_dim(), "w")) : std::nullopt;
    const std::optional<Tensor> vk =
        v ? std::optional<Tensor>(priv_signal(*v, M, K, noise_dim(), "v")) : std::nullopt;
    // the state and output at time point i, rows times the transposed matrices
    const auto at = [](const std::optional<Tensor> &s, int64_t i) {
        return s->slice(1, i, i + 1).squeeze(1);
    };
    const auto output = [&](const Tensor &x, int64_t i) {
        Tensor y = C_ ? x.matmul(C_->matrix_transpose()) : x;
        if (D_ && uk) y = y + at(uk, i).matmul(D_->matrix_transpose());
        if (k_) y = y + *k_;
        if (vk) y = y + at(vk, i).matmul(F_->matrix_transpose());
        return y;
    };
    std::vector<Tensor> xs{x0}, ys{output(x0, 0)};
    Tensor x = x0;
    for (int64_t i = 0; i < steps; ++i) {
        x = x.matmul(A_.matrix_transpose());
        if (B_ && uk) x = x + at(uk, i).matmul(B_->matrix_transpose());
        if (c_) x = x + *c_;
        if (wk) x = x + at(wk, i).matmul(E_->matrix_transpose());
        xs.push_back(x);
        ys.push_back(output(x, i + 1));
    }
    // the time points stack along axis 1, then the realization axis comes in front of it
    const Tensor X = Tensor::stack(xs, 1).expand_dims(1);
    const Tensor Y = Tensor::stack(ys, 1).expand_dims(1);
    return Trajectory(uk, X, Y, {}, time_step_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
