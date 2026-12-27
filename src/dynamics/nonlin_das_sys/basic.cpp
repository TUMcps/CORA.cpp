// basic - the small functions of NonlinDASys: accessors and shape queries
//
// See also: nonlin_das_sys

// CORA authors: Matthias Althoff
// CORA.cpp only: the small members of the class
// CORA: contDynamics/@nonlinDASys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/nonlin_das_sys/private/priv_on_columns.h"

#include <optional>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// ========================================  dynamics  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// The rows of the points run through the columns of CORA: a transpose is exact.
Tensor NonlinDASys::dynamics(const Tensor &x, const Tensor &y, const Tensor &u) const {
    return priv_on_columns(x, y, u, [&](const Tensor &xc, const Tensor &yc, const Tensor &uc) {
        return dynamics_columns(xc, yc, uc);
    });
}


// ======================================  dynamics_impl  ===================================== //
// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

/// Refused: f depends on the algebraic variables, f(x, y, u); use dynamics(x, y, u).
Tensor NonlinDASys::dynamics_impl(const Tensor & /*x*/, const std::optional<Tensor> & /*u*/) const {
    CORA_FAIL(Error::not_supported,
              "a differential-algebraic system has f(x, y, u), not f(x, u); use "
              "dynamics(x, y, u)");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
