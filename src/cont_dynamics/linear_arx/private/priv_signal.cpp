// priv_signal - the signals of a run of an ARX model: the first outputs and the inputs
//
// The first p outputs come as a matrix per run or as the window of outputs (oldest first, CORA's
// x0); the inputs as one vector, a row per time point, or a row per run and time point.
//
// Syntax:
//           Tensor y0 = priv_arx_initial(y0, p, q);
//
// Inputs:
//           y0, u - the signals, M, K, m - the number of runs, time points and inputs
//
// Outputs:
//           y0 (M, p, q), u (M, K, m), the window of inputs (M, (p + 1) m), the data points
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


// ===========================================  MAIN  =========================================== //

Tensor priv_arx_initial(const Tensor &y0, int64_t p, int64_t q) {
    const Shape &s = y0.shape();
    // the matrix (p, q), the runs (M, p, q), the window (p q) or the windows (M, p q)
    if (y0.ndim() == 2 && s[0] == p && s[1] == q) {
        return y0.reshape(Shape{1, p, q});
    }
    if (y0.ndim() == 3 && s[1] == p && s[2] == q) {
        return y0;
    }
    if (y0.ndim() == 1 && s[0] == p * q) {
        return y0.reshape(Shape{1, p, q});
    }
    if (y0.ndim() == 2 && s[1] == p * q) {
        return y0.reshape(Shape{s[0], p, q});
    }
    // any other shape is refused
    CORA_FAIL(Error::dimension_mismatch,
              "the first outputs must be (p, q), (M, p, q) or the window "
              "(p q) of the outputs, p = " +
                  std::to_string(p) + ", q = " + std::to_string(q));
}

Tensor priv_arx_inputs(const std::optional<Tensor> &u, const Tensor &like, int64_t M, int64_t K,
                       int64_t m, bool last_free) {
    // no inputs are zeros; one per step gets a zero last input
    if (!u) {
        return like.zeros_like(Shape{M, K, m});
    }
    const int64_t length = u->ndim() == 1 ? K : u->shape()[u->ndim() - 2];
    if (length == K - 1 && last_free) {
        const Tensor steps = priv_signal(*u, M, K - 1, m, "u");
        return Tensor::concat({steps, steps.zeros_like(Shape{M, 1, m})}, 1);
    }
    return priv_signal(length > K && u->ndim() > 1 ? u->slice(int(u->ndim()) - 2, 0, K) : *u, M, K,
                       m, "u");
}

Tensor priv_arx_window(const Tensor &u, int64_t k, int64_t p) {
    const int64_t M = u.shape()[0], m = u.shape()[2];
    return u.slice(1, k - p, k + 1).reshape(Shape{M, (p + 1) * m});
}


ArxPoints priv_arx_points(const Tensor &y, const std::optional<Tensor> &u, int64_t p) {
    const int64_t M = y.shape()[0], q = y.shape()[2];
    const int64_t K = u ? std::min(y.shape()[1], u->shape()[1]) : y.shape()[1];
    if (K <= p) {
        CORA_FAIL(Error::wrong_value, "identify: the trajectories are too short for an ARX model");
    }
    // the windows ending before every time point k >= p, all runs at once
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

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
