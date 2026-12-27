// support_function - the support function of a polygon
//
//           rho(d) = max { d'x | x in pgon }
//
// The largest of the bounds of d'x over the pieces, each the largest d'v over its vertices; -Inf
// for a polygon without piece.
//
// Syntax:
//           rho = pgon.support_function(d);
//           rho = pgon.support_function(d, type);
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
//
// See also: interval, priv_bound_dot

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/supportFunc_.m
// CORALean: ContSet/Polygon/Float/Operations/BoundDot.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "sets/polygon/private/priv.h"
#include <cstddef>
#include <limits>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Polygon::support_function_impl(const Tensor &d) const {
    // 1. the direction
    const std::vector<double> a = d.data();
    // 2. the best value
    double best = -std::numeric_limits<double>::infinity();
    // 3. over the pieces
    if (!pieces_.empty()) {
        const std::vector<Piece> hosts = priv_hosts(*this);
        const Point dir = {a[0], a[1]};
        // foldr maximum over the pieces, seeded with the first one's bound
        best = priv_bound_dot(hosts.front(), dir);
        for (std::size_t i = hosts.size(); i-- > 0;) {
            best = priv_maximum(priv_bound_dot(hosts[i], dir), best);
        }
    }
    // 4. the value
    return Tensor::like(d, {best}, {});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
