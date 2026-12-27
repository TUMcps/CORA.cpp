// dim - the number of rows or columns of the elements of a zonotope
//
// A vector zonotope of dimension n is a column (n, 1). A matrix set without rows or columns is what
// CORA calls empty (isempty).
//
// Syntax:
//           k = A.dim(rc);
//
// Inputs:
//           A - a zonotope or a matrix zonotope
//           rc - 1 for the rows, 2 for the columns of the elements
//
// Outputs:
//           k - the number of rows or columns
//
// See also: Zonotope::elem_shape

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: matrixSet/@matZonotope/dim.m
// CORA: matrixSet/@matZonotope/size.m
// CORA: matrixSet/@matZonotope/isempty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if rc of Zonotope::dim is neither 1 nor 2.
void aux_check_inputs(int rc) {
    if (!(rc == 1 || rc == 2)) {
        CORA_FAIL(Error::wrong_value, std::string("rc must be 1 (rows) or 2 (columns)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int64_t Zonotope::dim(int rc) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(rc);
    }

    // 1. rows or columns of the elements
    return elem_rank_ == 2 ? c_.size(rc - 3) : (rc == 1 ? dim() : 1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
