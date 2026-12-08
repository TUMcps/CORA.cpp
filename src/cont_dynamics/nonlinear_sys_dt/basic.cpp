// basic - the small functions of NonlinearSysDT: the state map and the output equation at points
//
// The shapes are checked as in NonlinearSys::dynamics (Error::dimension_mismatch).
//
// Syntax:
//           x_next = sys.next_state(x);
//           x_next = sys.next_state(x, u);
//           y = sys.output(x);
//           y = sys.output(x, u);
//
// Inputs:
//           sys - a discrete-time nonlinear system with n states, m inputs and p outputs
//           x - the states, N points (N, n) or one point (n)
//           u - the inputs, N rows (N, m) or one input (m) for all points; none for a system
//             without inputs
//
// Outputs:
//           x_next - f(x, u), the states one step on, (N, n) for N points or (n) for one point
//           y - g(x, u), the outputs, (N, p) for N points or (p) for one point
//
// See also: nonlinear_sys_dt, NonlinearSys::dynamics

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

/// g at x and u.
Tensor NonlinearSysDT::output(const Tensor &x, const std::optional<Tensor> &u) const {
    return output_.dynamics(x, u);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
