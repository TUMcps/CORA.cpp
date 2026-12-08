// generators - the generator matrix of an ellipsoid
//
//                    G' G = Q,   G = sqrt(D) U'  for Q = U D U'
//
// The rows are the generators, as for a zonotope. The empty ellipsoid has none, (0, n).
//
// Syntax:
//           G = E.generators();
//
// Inputs:
//           E - ellipsoid of dimension n
//
// Outputs:
//           G - generators (batch..., n, n), one per row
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
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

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
