// priv_go - the GO model of a nonlinear discrete-time system linearized along a run
//
// compute_go and conform share it: conform adds the disturbance w to the next state and the noise
// v to the output, which enter the linearization as the identity.
//
// Syntax:
//           GOModel G = priv_go_linearized(sys, x0, u, K, r, s);
//
// See also: nonlinear_sys_dt/compute_go.cpp, nonlinear_sys_dt/conform.cpp

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declaration of the run behind CORA's computeGO.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>

namespace cora::dynamics {

/// The GO model of K time points along the run from x0 (n) under the inputs u (K, m + r + s) =
/// [u; w; v] (r: w of n components added to the next state, s: v of p added to the output; 0:
/// none): A, B, C, D and the nominal run x (1, K + 1, n), y (1, K, p).
GOModel priv_go_linearized(const NonlinearSysDT &sys, const Tensor &x0,
                           const std::optional<Tensor> &u, int64_t K, int64_t r, int64_t s);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
