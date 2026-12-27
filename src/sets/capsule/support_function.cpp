// support_function - the support function of a capsule
//
// The largest value of d'x over the capsule is d'c + |d'g| + r |d|. The empty capsule has -Inf.
//
// Syntax:
//           val = C.support_function(d);
//           val = C.support_function(d, type);
//
// Inputs:
//           C - a capsule of dimension n
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           val - the largest value of d'x (...)
//
// See also: interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "sets/capsule/private/priv.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Capsule::support_function_impl(const Tensor &d) const {
    // 1. direction as a column, and as a row
    const Tensor column = d.expand_dims(-1), dt = column.matrix_transpose();
    // 2. the points of the axis and of the ball add, in this order, on columns
    const Tensor val =
        dt.matmul(cc()).add(dt.matmul(gc()).abs()).add(rc().multiply(priv_norm(column)));
    // 3. the empty capsule has the support -infinity
    return Tensor::where(priv_empty_mask(*this),
                         val.full_like(val.shape(), -std::numeric_limits<double>::infinity()), val)
        .squeeze(-1)
        .squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
