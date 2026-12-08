// priv_range_factor - the factor U_r sqrt(D_r) of an ellipsoid on its range
//
// The first r columns of generators(), r the rank of Q: a matrix (n, r) with G G' = Q. Not a batch.
//
// Syntax:
//           Tensor G = priv_range_factor(E);
//
// Inputs:
//           E - an unbatched, nonempty ellipsoid
//
// Outputs:
//           G - (n, r), without columns for Q = 0
//
// See also: priv_rank, Ellipsoid::generators
//
// References:
//    [1] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_range_factor(const Ellipsoid &E) {
    // 1. the rank r of Q
    const int64_t rank = static_cast<int64_t>(priv_rank(E.Q(), E.tol()).item());
    // 2. the first r generator columns
    return priv_generator_columns(E.Q()).slice(1, 0, rank);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
