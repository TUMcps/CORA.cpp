// at - the linear system of one matrix of the set
//
//           x' = (C + sum_i p_i G_i) x + B u + c
//
// The matrix zonotope C + sum_i p_i G_i of the system at the parameters p. The right-hand side of a
// linear parametric system at given parameters is the dynamics of this system.
//
// Syntax:
//           LinearSys member = sys.at(p);
//
// Inputs:
//           sys - a linear parametric system whose set A has h generators
//           p - the parameters (h), each in [-1, 1] (Error::wrong_value otherwise)
//
// Outputs:
//           member - the linear system x' = A(p) x + B u + c
//
// Guarantee: exact
//
// See also: simulate, LinearSys

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinParamSys::at are wrong.
void aux_check_inputs(const LinParamSys &self, const Tensor &p) {
    const int64_t h = self.A().nr_generators();
    if (!(p.ndim() == 1 && p.size(0) == h)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "p needs one parameter per generator of A (" + std::to_string(h) + ")");
    }
    // outside [-1, 1] the matrix is not in the set
    for (const double v : p.data()) {
        if (!(std::abs(v) <= 1.0)) {
            CORA_FAIL(Error::wrong_value,
                      "every parameter must be in [-1, 1], got " + std::to_string(v));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearSys LinParamSys::at(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. the generators times their parameters
    const Tensor scaled = A_.generators().multiply(p.expand_dims(-1).expand_dims(-1));
    // 2. the matrix of the set, with B and c
    return LinearSys(A_.center() + scaled.sum(0), B_, c_, std::nullopt);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
