// support_function - the largest value of a linear function over a set
//
// The class computes it from its data: a closed formula for a zonotope, a capsule, an ellipsoid and
// an interval, a linear program for a polytope or a constrained zonotope with constraints, an upper
// bound for a polynomial zonotope. The empty set has -Inf along every direction; the whole space
// has Inf along every direction but zero. Error::dimension_mismatch if d is not a vector of
// dimension n.
//
//           rho(d) = max_{x in S} d'x,    min_{x in S} d'x = -rho(-d)
//
// The least value and the range follow from it for every class; the least value of the empty set is
// Inf.
//
// Syntax:
//           rho = S.support_function(d);
//           rho = S.support_function(d, type);
//           I = S.support_function_range(d);
//
// Inputs:
//           S - a set of dimension n
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the support function value (...)
//           I - the interval (..., 1) of the values of d'x, empty for the empty set
//
// See also: interval, Zonotope::support_function_impl

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/supportFunc.m
// CORA: contSet/@contSet/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "sets/cont_set/private/priv_direction_bounds.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ContSet::support_function(const Tensor &dir, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_directions(broadcast_operand(dir), dim(), type, 0);
    }

    // 1. directions with the axes of the elements
    const Tensor d = broadcast_operand(dir);

    // 2. the class checks the rest
    checks.hand_over();

    // 3. the least value: the negative of the largest one along the opposite direction
    if (type == "lower") {
        return 0.0 - support_function_impl(-d);
    }
    // 4. the class operation
    return support_function_impl(d);
}

Interval ContSet::support_function_range(const Tensor &d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_directions(d, dim(), "upper", 0);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. from the least to the largest value
    return priv_range_of(support_function(d, "lower"), support_function(d, "upper"));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
