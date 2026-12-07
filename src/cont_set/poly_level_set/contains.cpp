// contains - the contains of PolyLevelSet
//
// Syntax:
//           res = P.contains(x);
//           res = P.contains(x, tol);
//
// Inputs:
//           x - a Tensor
//           tol - a Tol
//
// Outputs:
//           res - a bool
//
// See also: poly_level_set

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of PolyLevelSet, split from poly_level_set.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyLevelSet::contains are wrong.
void aux_check_inputs(const Tol &tol, const Tensor &x, int64_t p) {
    // points of the p variables, and a valid tolerance
    if (!(is_vector(x, p))) {
        CORA_FAIL(Error::dimension_mismatch, "contains: the points must be (..., " +
                                                 std::to_string(p) + "), got the shape " +
                                                 shape_text(x.shape()));
    }
    check_tol(tol, x.dtype(), "contains");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool PolyLevelSet::contains(const Tensor &x, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, x, p_);
    }

    // 1. the box [-1, 1]^p, then the rows
    const double t = resolve_tol(tol, x.dtype());

    // 2. outside the box
    if (x.numel() > 0 && x.abs().max().item() > 1.0 + t) {
        return false;
    }
    // 3. the rows
    return num_rows() == 0 || level_set().contains(x, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
