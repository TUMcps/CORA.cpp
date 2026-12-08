// priv - the private functions of linear_arx and nonlinear_arx: the signals of a run
//
// Not for callers of the classes: simulate, general_output_model, reach and conform of both ARX
// models use them. A run reads the first p outputs as given and the inputs at every time point.
//
// Syntax:
//           Tensor y0 = priv_arx_initial(y0, p, q);
//           Tensor u = priv_arx_inputs(u, M, K, m, true);
//
// See also: linear_arx.h, nonlinear_arx.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of the ARX models.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>

namespace cora::dynamics {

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

/// The suite of an ARX model of order p, q outputs and m inputs in conformance: the initial state
/// is the window of the first p measured outputs (of the first sample); the noise V has q
/// components, a disturbance W is refused (as CORA's augment_u_with_w).
ConformSuite priv_arx_conform_suite(const Trajectory &suite, const ReachProblem<> &problem,
                                    int64_t p, int64_t q, int64_t m, double time_step,
                                    const Tensor &like, const char *op);

/// The data of a linear ARX model at the centers of the sets, V entering as B_0 = I.
ConformData priv_arx_conform_data(const LinearARX &sys, const ConformSuite &s);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
