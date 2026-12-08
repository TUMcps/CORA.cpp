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

#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>


namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::validate_state are wrong.
void aux_check_inputs(const Tensor &x, const Tensor &y, int64_t n, int64_t p, const char *op) {
    if (!(x.defined() && y.defined() && x.shape() == std::vector<int64_t>({n}) &&
          y.shape() == std::vector<int64_t>({p}))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(op) + ": the state must be a vector (" + std::to_string(n) +
                      ") and the algebraic variables (" + std::to_string(p) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void NonlinDASys::validate_state(const char *op, const Tensor &x, const Tensor &y) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(x, y, n_, p_, op);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
