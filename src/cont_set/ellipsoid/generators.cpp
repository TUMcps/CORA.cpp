// generators - the generator matrix of an ellipsoid, as CORA's ellipsoid.generators
//
// One generator per row, as a zonotope's (#163): CORA's matrix transposed. The empty ellipsoid
// has none, (0, n).
//
// Syntax:
//           Tensor G = E.generators();
//
// Inputs:
//           -
//
// Outputs:
//           G - sqrt(D) U' for the singular value decomposition Q = U D U', G' G = Q (..., n, n)
//
// See also: ellipsoid_norm, Zonotope::generators

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@ellipsoid/generators.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::generators() const {
    // check inputs
    InputChecks checks;

    // 1. empty: none
    if (priv_is_empty(*this)) {
        return q_.zeros_like({0, dim()});
    }
    // 2. the generators
    return priv_generator_columns(Q_).matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
