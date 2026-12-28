// basic - the operations that every system has, at no single parameter
//
// Syntax:
//           sys.dynamics(x, u);
//
// Inputs:
//           sys - a nonlinear system with uncertain parameters
//           x - the points (N, n)
//           u - the inputs (N, m)
//
// Outputs:
//           none - Error::not_supported is raised, as the right-hand side needs parameters
//
// See also: at

// CORA.cpp only: the base class of the systems asks for one right-hand side

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// ========================================  dynamics  ======================================== //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// Refused: the parameters are any of a set, so there is no single vector field.
Tensor NonlinParamSys::dynamics_impl(const Tensor & /*x*/,
                                     const std::optional<Tensor> & /*u*/) const {
    CORA_FAIL(Error::not_supported,
              "a system with uncertain parameters has no single vector field; take that of "
              "at(p)");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
