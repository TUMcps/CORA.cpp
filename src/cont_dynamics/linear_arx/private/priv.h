// priv - the private functions of linear_arx and nonlinear_arx: the signals of a run
//
// Not for callers of the classes: simulate, compute_go and reach of both ARX models use them. A run
// reads the first p outputs as given and the inputs at every time point.
//
// Syntax:   Tensor y0 = priv_arx_initial(y0, p, q);
//           Tensor u = priv_arx_inputs(u, M, K, m, true);
// See also: linear_arx.h, nonlinear_arx.h
//
// CORA.cpp only: the declarations of the private functions of the ARX models.
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

#include "cora/global/tensor/tensor.h"

#include <optional>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

/// The first p outputs of M runs (M, p, q), from (p, q), (M, p, q) or the window (p q) or (M, p q).
Tensor priv_arx_initial(const Tensor &y0, int64_t p, int64_t q);

/// The inputs (M, K, m) of K time points from one vector, (K, m), (M, K, m) or none (zeros); one
/// per step (K - 1) is taken with a zero last input if `last_free` (CORA: when B_0 = 0).
Tensor priv_arx_inputs(const std::optional<Tensor> &u, const Tensor &like, int64_t M, int64_t K,
                       int64_t m, bool last_free);

/// The inputs u(k - p .. k) of the runs (M, K, m), oldest first: (M, (p + 1) m).
Tensor priv_arx_window(const Tensor &u, int64_t k, int64_t p);

/// The data points of ARX identification from the outputs y (M, K, q) and the inputs (M, K_u, m)
/// or none: the windows of p outputs (N, p q), of p + 1 inputs (N, (p + 1) m; undefined without)
/// and the outputs that follow (N, q), one per time point k >= p of every run.
struct ArxPoints {
    Tensor windows, inputs, next;
};
ArxPoints priv_arx_points(const Tensor &y, const std::optional<Tensor> &u, int64_t p);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
