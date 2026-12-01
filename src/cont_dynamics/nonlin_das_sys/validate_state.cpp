// validate_state - the validate_state of NonlinDASys
//
// Syntax:
//           N.validate_state(op, x, y);
//
// Inputs:
//           op - a char
//           x - a Tensor
//           y - a Tensor
//
// Outputs:
//           -
//
// See also: nonlin_das_sys

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlin_das_sys/private/priv_second.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

#include <mutex>

namespace cora {


// ===========================================  MAIN  =========================================== //

void NonlinDASys::validate_state(const char *op, const Tensor &x, const Tensor &y) const {
    detail::Validation checks; // ---
    CORA_CHECK(x.defined() && y.defined() && x.shape() == std::vector<int64_t>({n_}) &&
                   y.shape() == std::vector<int64_t>({p_}),
               Error::dimension_mismatch, [&] {
                   return std::string(op) + ": the state must be a vector (" + std::to_string(n_) +
                          ") and the algebraic variables (" + std::to_string(p_) + ")";
               });
    // end of input checks ---
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
