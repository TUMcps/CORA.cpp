// basic - the small functions of LinParamSys: what a system of uncertain parameters refuses
//
// The matrix A is any of a set, so there is no single vector field, flow or trajectory: the
// reachable sets of reach enclose them all. The entry points of every system
// (ContDynamics::dynamics, ContDynamics::flow, Dynamics::simulate) raise Error::not_supported for
// it.
//
// See also: lin_param_sys

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// ========================================  simulate  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

/// Refused: the matrix is any of a set, so there is no single solution from a start point.
Trajectory LinParamSys::simulate_impl(const SimulationProblem & /*problem*/) const {
    CORA_FAIL(Error::not_supported, "simulate: a linear parametric system has no single solution");
}


// ========================================  dynamics  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

/// Refused: the matrix is any of a set, so there is no single vector field.
Tensor LinParamSys::dynamics_impl(const Tensor & /*x*/, const std::optional<Tensor> & /*u*/) const {
    CORA_FAIL(Error::not_supported,
              "dynamics: a linear parametric system has no single vector field");
}


// ==========================================  flow  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

/// Refused: the matrix is any of a set, so there is no single state after a time.
Tensor LinParamSys::flow_impl(const Tensor & /*x*/, const std::optional<Tensor> & /*u*/,
                              double /*tau*/, const Tensor & /*offset*/) const {
    CORA_FAIL(Error::not_supported,
              "simulate: a location of a linear parametric system has no single flow");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
