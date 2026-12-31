// constraints_satisfied - a sufficient test that all of a zonotope satisfies C x < d
//
// The test bounds each row: the upper bound of the interval enclosure of C Z must be below d. For a
// batch it must hold for every member.
//
// Syntax:
//           res = Z.constraints_satisfied(C, d);
//
// Inputs:
//           Z - a zonotope of dimension n
//           C - the constraint matrix (k, n)
//           d - the offsets (..., k)
//
// Outputs:
//           res - true if C x < d holds for every x in Z; false says nothing
//
// See also: interval, linear_map

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/constrSat.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::constraints_satisfied are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &C, const Tensor &d) {
    if (!(C.ndim() >= 2 && C.shape()[C.ndim() - 1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "C must have " + std::to_string(self.dim()) +
                      " columns (the dimension of the zonotope), got the shape " +
                      shape_text(C.shape()));
    }
    if (!(is_vector(d, C.shape()[C.ndim() - 2]))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "d must be a vector (..., k) with one entry per row of C, "
                  "got the shape " +
                      shape_text(d.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::constraints_satisfied(const Tensor &C, const Tensor &d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, C, d);
    }

    // 1. the upper bounds (..., k) of C x against d (..., k)
    const Tensor below =
        with_tensor_shape(*this, {}).linear_map(C).interval().sup().detach().less(d.detach());
    // 2. satisfied if every bound is below
    return below.min().item() != 0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
