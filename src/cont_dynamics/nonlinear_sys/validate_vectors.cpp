// validate_vectors - the check of a point of the states and inputs given as vectors
//
// Raises Error::dimension_mismatch if x or u has another shape.
//
// Syntax:
//           sys.validate_vectors(op, x, u);
//
// Inputs:
//           sys - a nonlinear system with n states and m inputs
//           op - the name of the operation, for the message
//           x - the point of the states, expected as a vector (n)
//           u - the point of the inputs, expected as a vector (m); required if m > 0
//
// Outputs:
//           none - the function returns normally if x and u have the expected shapes
//
// See also: validate_point

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>


namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::validate_vectors are wrong.
void aux_check_inputs(const Tensor &x, int64_t n, const char *op, int64_t m,
                      const std::optional<Tensor> &u) {
    // the point and the input are vectors
    if (!(x.defined() && x.shape() == std::vector<int64_t>({n}))) {
        CORA_FAIL(Error::dimension_mismatch, std::string(op) + ": the point must be a vector (" +
                                                 std::to_string(n) + "), got the shape " +
                                                 (x.defined() ? shape_text(x.shape()) : "none"));
    }
    // the input is needed exactly when the system has inputs
    if (!(m == 0 || (u && u->defined() && u->shape() == std::vector<int64_t>({m})))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(op) + ": the input must be a vector (" + std::to_string(m) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void NonlinearSys::validate_vectors(const char *op, const Tensor &x,
                                    const std::optional<Tensor> &u) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(x, n_, op, m_, u);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
