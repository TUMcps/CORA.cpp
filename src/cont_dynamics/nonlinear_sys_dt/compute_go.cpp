// compute_go - the GO model of a discrete-time nonlinear system linearized along a run
//
// Along the nominal run x(k+1) = f(x(k), u(k)), y(k) = g(x(k), u(k)) from x0, the system is
// linearized at every step: A_k, B_k are the Jacobians of f and C_k, D_k those of g at (x(k),
// u(k)). The outputs of a nearby run are, to first order, linear in its initial state and its
// inputs with the matrices of the time-varying linear system (priv_go_linearized): C (K, r, n) =
// C_k A_(k-1) .. A_0 and D (K, K, r, m) = C_k A_(k-1) .. A_(j+1) B_j for j < k, D_k for j = k.
//
// Raises Error::wrong_value if steps < 1; Error::dimension_mismatch if x0 or u has another shape.
//
// Syntax:
//           G = sys.compute_go(steps, x0);
//           G = sys.compute_go(steps, x0, u);
//
// Inputs:
//           sys - a discrete-time nonlinear system with n states, m inputs and r outputs
//           steps - the number K of time points, at least 1
//           x0 - the initial state (n)
//           u - the inputs: one for all time points (m), or one per time point (K, m); optional,
//             none for a system without inputs
//
// Outputs:
//           G - the GO model: the matrices A, B, C, D, and the nominal run x (1, K + 1, n) and y
//             (1, K, r)
//
// See also: conform, LinearSysDT::compute_go
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      01-December-2026 (Tobias Ladner)
//                08-December-2026 (Tobias Ladner)

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearSysDT/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv_go.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSysDT::compute_go are wrong.
void aux_check_inputs(int64_t K, const Tensor &x0, int64_t n, int64_t m,
                      const std::optional<Tensor> &u) {
    if (!(K >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("compute_go: needs at least one time point"));
    }
    if (!(x0.ndim() == 1 && x0.shape()[0] == n)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("compute_go: x0 must be one state (n)"));
    }
    if (!(m == 0 || (u && ((u->ndim() == 1 && u->shape()[0] == m) ||
                           (u->ndim() == 2 && u->shape()[0] >= K && u->shape()[1] == m))))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("compute_go: u must be (m) or (K, m)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

GOModel NonlinearSysDT::compute_go(int64_t steps, const Tensor &x0,
                                   const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(steps, x0, dim(), input_dim(), u);
    }

    // 1. the number of inputs
    const int64_t m = input_dim();
    // 2. the inputs at every time point: none
    std::optional<Tensor> u_k;
    // 3. or the given one repeated, or the given signal
    if (m > 0) {
        u_k = u->ndim() == 1 ? u->expand_dims(0).broadcast_to(Shape{steps, m})
                             : u->slice(0, 0, steps);
    }
    // 4. the run and its Jacobians
    return priv_go_linearized(*this, x0, u_k, steps, 0, 0);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
