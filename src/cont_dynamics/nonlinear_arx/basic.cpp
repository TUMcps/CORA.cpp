// basic - the small functions of NonlinearARX: the next output at windows
//
// The shapes are checked as in NonlinearSys::dynamics (Error::dimension_mismatch).
//
// Syntax:
//           y = sys.next_output(window, inputs);
//
// Inputs:
//           sys - a nonlinear ARX model of order p with q outputs and m inputs
//           window - the past outputs of N runs, oldest first (N, p q) or one run (p q)
//           inputs - the p + 1 latest inputs of N runs, oldest first (N, (p + 1) m) or one run ((p
//             + 1) m); none for a model without inputs
//
// Outputs:
//           y - f(window, inputs), the next outputs (N, q) or (q)
//
// See also: nonlinear_arx, simulate

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <optional>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// =======================================  next_output  ====================================== //
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// f at the rows of windows (N, p q) and inputs (N, (p + 1) m): (N, q).
Tensor NonlinearARX::next_output(const Tensor &window, const std::optional<Tensor> &inputs) const {
    return f_.dynamics(window, m_ > 0 ? inputs : std::nullopt);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
