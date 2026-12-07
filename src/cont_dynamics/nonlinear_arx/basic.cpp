// basic - the small functions of NonlinearARX: accessors and shape queries
//
// See also: nonlinear_arx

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

/// f at the rows of windows (N, p q) and inputs (N, (p + 1) m) (CORA's mFile): (N, q).
Tensor NonlinearARX::next_output(const Tensor &window, const std::optional<Tensor> &inputs) const {
    return f_.dynamics(window, m_ > 0 ? inputs : std::nullopt);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
