// mat_zonotope - a zonotope as a matrix zonotope of column matrices
//
// The center is the (n, 1) matrix of c, each generator the (n, 1) matrix of a generator of Z.
//
// Syntax:
//           Zonotope M = Z.mat_zonotope();
//
// Inputs:
//           Z - a zonotope of dimension n
//
// Outputs:
//           M - the same set as a matrix zonotope of n x 1 matrices
//
// See also: stacked, Zonotope::matrix

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   01-January-2027
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Tobias Ladner
// CORA: contSet/@zonotope/matZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::mat_zonotope are wrong.
void aux_check_inputs(int64_t elem_rank) {
    if (!(elem_rank == 1)) {
        CORA_FAIL(Error::not_supported, std::string("a vector zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::mat_zonotope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(elem_rank_);
    }

    // 1. shape of the generators
    Shape shape = G_.shape();
    // 2. as (..., m, n, 1): one column matrix per generator
    shape.push_back(1);
    // 3. matrix zonotope
    return priv_keep_ids(matrix(c_.expand_dims(-1), G_.reshape(shape)), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
