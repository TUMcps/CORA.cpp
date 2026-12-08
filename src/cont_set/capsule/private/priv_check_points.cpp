// priv_check_points - why a matrix is no list of points of a capsule's space
//
// Syntax:
//           priv_check_points(C, p);
//
// Inputs:
//           C - capsule
//           p - the points as rows (..., n), or anything else
//           operation - the name of the operation in the message
//
// See also: Capsule::contains, Capsule::is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB checks the dimensions with equalDimCheck

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_points(const Capsule &C, const Tensor &p, const char *operation) {
    // 1. raise a dimension mismatch unless p holds points (..., n) of the capsule's dimension n
    if (!p.defined() || !is_vector(p, C.dim())) {
        CORA_FAIL(
            Error::dimension_mismatch,
            std::string(operation) + ": " +
                ("the points must be (..., " + std::to_string(C.dim()) + "), one per row, got " +
                 (p.defined() ? "the shape " + shape_text(p.shape()) : std::string("no tensor"))));
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
