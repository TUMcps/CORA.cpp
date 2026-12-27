// support_vector - the vertex of a polygon that is farthest in a direction
//
// The vertex v of the pieces with the largest d'v, the first of several.
//
// Syntax:
//           auto [rho, x, factors] = pgon.support_vector(d);
//           auto [rho, x, factors] = pgon.support_vector(d, type);
//
// Inputs:
//           pgon - a polygon
//           d - the direction (2)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the support function value, a number ()
//           x - the vertex (2) with d'x = rho
//           factors - none
//
// See also: support_function

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polygon/polygon.h"
#include "sets/polygon/private/priv.h"

#include <limits>
#include <optional>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SupportVector Polygon::support_vector_impl(const Tensor &d) const {
    // 1. no vertex yet
    const std::vector<double> a = d.data();
    double best = -std::numeric_limits<double>::infinity();
    Point x = {0.0, 0.0};
    // 2. the best vertex of all pieces
    for (const Piece &piece : priv_hosts(*this)) {
        for (const Point &v : piece) {
            const double value = a[0] * v[0] + a[1] * v[1];
            if (value > best) {
                best = value;
                x = v;
            }
        }
    }
    // 3. with the value
    return {support_function_impl(d), Tensor::like(d, {x[0], x[1]}, {2}), std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
