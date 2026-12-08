// basic - the small functions of NonlinearSysDT: accessors and shape queries
//
// See also: nonlinear_sys_dt

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// =======================================  next_state  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// The rows of the points run through f: the state and the output equation are evaluated alike.
Tensor NonlinearSysDT::next_state(const Tensor &x, const std::optional<Tensor> &u) const {
    return state_.dynamics(x, u);
}


// =========================================  output  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// g at x and u (CORA's out_mFile).
Tensor NonlinearSysDT::output(const Tensor &x, const std::optional<Tensor> &u) const {
    return output_.dynamics(x, u);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
