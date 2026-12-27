// support_vector - the point of an ellipsoid that is farthest in a direction
//
//           x = q + Q d / sqrt(d'Q d),
//
// the center where d'Q d = 0: the ellipsoid is flat along d, and every point has the value d'q.
//
// Syntax:
//           auto [rho, x, factors] = E.support_vector(d);
//           auto [rho, x, factors] = E.support_vector(d, type);
//
// Inputs:
//           E - an ellipsoid of dimension n
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the support function value (...)
//           x - the point (..., n) of E with d'x = rho
//           factors - none
//
// See also: support_function
//
// References: none (the maximizer of a linear function over an ellipsoid)

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <optional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SupportVector Ellipsoid::support_vector_impl(const Tensor &d) const {
    // 1. the value
    const Tensor rho = support_function_impl(d);
    // 2. it is -Inf for the empty ellipsoid, which has no matrix to compute with
    if (priv_is_empty(*this)) {
        return {rho, d.zeros_like(), std::nullopt};
    }
    // 3. the image Q d and the squared spread d'Q d
    const Tensor column = d.expand_dims(-1), image = Q_.matmul(column);
    const Tensor spread = column.matrix_transpose().matmul(image);
    // 4. a flat direction moves nothing; the root of the placeholder 1 keeps its gradient finite
    const Tensor extends = spread.greater(spread.zeros_like());
    const Tensor root = Tensor::where(extends, spread, spread.ones_like()).sqrt();
    const Tensor step = Tensor::where(extends, image.divide(root), image.zeros_like());
    // 5. from the center
    return {rho, q_ + step.squeeze(-1), std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
