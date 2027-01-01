// stacked - a matrix zonotope as a zonotope of stacked matrices
//
// Its points are the stacked matrices of A.
//
// Syntax:
//           Zonotope Z = A.stacked();
//
// Inputs:
//           A - a matrix zonotope with center (batch..., rows, cols)
//
// Outputs:
//           Z - the zonotope of rows * cols dimensions: the center and the generators of A, stacked
//
// See also: contains, representsa, Zonotope::matrix

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::stacked are wrong.
void aux_check_inputs(int64_t elem_rank) {
    if (!(elem_rank == 2)) {
        CORA_FAIL(Error::not_supported, std::string("a matrix zonotope (Zonotope::matrix)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::stacked() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(elem_rank_);
    }

    // 1. the number of generators
    const int64_t h = G_.size(-3);
    // 2. zonotope of the stacked columns, the stacked generators one per row
    return priv_keep_ids(
        {priv_stack_columns(c_).squeeze(-1),
         G_.matrix_transpose().reshape(priv_replace_tail(G_, 3, {h, G_.size(-2) * G_.size(-1)}))},
        *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
