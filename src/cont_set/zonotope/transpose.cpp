// transpose - the transpose of a matrix zonotope
//
// Syntax:
//           Zonotope T = A.transpose();
//
// Inputs:
//           A - a matrix zonotope with center (batch..., rows, cols)
//
// Outputs:
//           T - the center and every generator transposed: the set of the transposed matrices
//
// See also: matmul, Zonotope::matrix

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: matrixSet/@matZonotope/transpose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::transpose are wrong.
void aux_check_inputs(int64_t elem_rank) {
    if (!(elem_rank == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("transpose: a matrix zonotope (Zonotope::matrix)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::transpose() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(elem_rank_);
    }

    // 1. transposed center and generators
    return matrix(c_.matrix_transpose(), G_.matrix_transpose());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
