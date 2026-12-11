// priv_arx_signals - the signals of a run of an ARX model: outputs, inputs and data points
//
// The first p outputs come as a matrix per run or as the window of outputs (oldest first); the
// inputs as one vector, a row per time point, or a row per run and time point. The data points
// of identification are the windows of p outputs and p + 1 inputs and the output that follows.
//
// Syntax:
//           Tensor Y0 = priv_arx_initial(y0, p, q);
//           Tensor U = priv_arx_inputs(u, like, M, K, m, last_free);
//           Tensor window = priv_arx_window(u, k, p);
//           ArxPoints points = priv_arx_points(y, u, p);
//
// Inputs:
//           y0 - first outputs: (p, q), (M, p, q), the window (p q) or the windows (M, p q)
//           u - inputs: a vector (m), (K, m) or (M, K, m); none for zeros
//           like - a tensor of the dtype and device of the result
//           y - outputs (M, K, q)
//           M - the number of runs
//           K - the number of time points
//           m - the number of inputs
//           p - the order of the model
//           q - the number of outputs
//           k - the time point the window ends at
//           last_free - whether K - 1 inputs get a zero last input
//
// Outputs:
//           Y0 - the first outputs (M, p, q)
//           U - the inputs (M, K, m)
//           window - the inputs u(k - p .. k), oldest first (M, (p + 1) m)
//           points - the windows of outputs, of inputs and the outputs that follow
//
// See also: simulate

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points ending before the time points k = p, ..., K - 1 of all runs, one block of rows per k.
ArxPoints aux_stack_points(const Tensor &y, const std::optional<Tensor> &u, int64_t p, int64_t K) {
    const int64_t M = y.shape()[0], q = y.shape()[2];
    std::vector<Tensor> windows, inputs, next;
    for (int64_t k = p; k < K; ++k) {
        windows.push_back(y.slice(1, k - p, k).reshape(Shape{M, p * q}));
        if (u) {
            inputs.push_back(priv_arx_window(*u, k, p));
        }
        next.push_back(y.slice(1, k, k + 1).squeeze(1));
    }
    return {Tensor::concat(windows, 0), u ? Tensor::concat(inputs, 0) : Tensor(),
            Tensor::concat(next, 0)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_arx_initial(const Tensor &y0, int64_t p, int64_t q) {
    // 1. the shape of the first outputs
    const Shape &s = y0.shape();
    // 2. the matrix (p, q) is the outputs of one run
    if (y0.ndim() == 2 && s[0] == p && s[1] == q) {
        return y0.reshape(Shape{1, p, q});
    }
    // 3. the runs (M, p, q) are the outputs already
    if (y0.ndim() == 3 && s[1] == p && s[2] == q) {
        return y0;
    }
    // 4. the window (p q) is the outputs of one run
    if (y0.ndim() == 1 && s[0] == p * q) {
        return y0.reshape(Shape{1, p, q});
    }
    // 5. the windows (M, p q) are the outputs of M runs
    if (y0.ndim() == 2 && s[1] == p * q) {
        return y0.reshape(Shape{s[0], p, q});
    }
    // 6. any other shape is refused
    CORA_FAIL(Error::dimension_mismatch,
              "the first outputs must be (p, q), (M, p, q) or the window "
              "(p q) of the outputs, p = " +
                  std::to_string(p) + ", q = " + std::to_string(q));
}

Tensor priv_arx_inputs(const std::optional<Tensor> &u, const Tensor &like, int64_t M, int64_t K,
                       int64_t m, bool last_free) {
    // 1. no inputs are zeros
    if (!u) {
        return like.zeros_like(Shape{M, K, m});
    }
    // 2. the time points the inputs are given at
    const int64_t length = u->ndim() == 1 ? K : u->shape()[u->ndim() - 2];
    // 3. one input per step (K - 1) gets a zero last input
    if (length == K - 1 && last_free) {
        const Tensor steps = priv_signal(*u, M, K - 1, m, "u");
        return Tensor::concat({steps, steps.zeros_like(Shape{M, 1, m})}, 1);
    }
    // 4. the inputs of the first K time points, brought to (M, K, m)
    return priv_signal(length > K && u->ndim() > 1 ? u->slice(int(u->ndim()) - 2, 0, K) : *u, M, K,
                       m, "u");
}

Tensor priv_arx_window(const Tensor &u, int64_t k, int64_t p) {
    // 1. the number of runs and of inputs
    const int64_t M = u.shape()[0], m = u.shape()[2];
    // 2. the inputs u(k - p .. k) of every run in one row
    return u.slice(1, k - p, k + 1).reshape(Shape{M, (p + 1) * m});
}


ArxPoints priv_arx_points(const Tensor &y, const std::optional<Tensor> &u, int64_t p) {
    // 1. the number of time points that the outputs and the inputs share
    const int64_t K = u ? std::min(y.shape()[1], u->shape()[1]) : y.shape()[1];
    // 2. the trajectories need more time points than the order
    if (K <= p) {
        CORA_FAIL(Error::wrong_value, "identify: the trajectories are too short for an ARX model");
    }
    // 3. the points of every time point k >= p of all runs, stacked
    return aux_stack_points(y, u, p, K);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
