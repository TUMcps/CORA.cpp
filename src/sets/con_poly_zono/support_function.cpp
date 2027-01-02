// support_function - the least and the largest value of a linear function over the set
//
// The constrained polynomial zonotope is mapped to the line by each direction, and the image is
// bounded with the constraints. support_function(d) ignores them. "quadProg" is
// Error::not_supported: CORA's bound can cut off a part of the set (docs/cora-differences.md).
//
// Syntax:
//           rho = cPZ.support_function(d, type, method);
//           rho = cPZ.support_function(d, type, method, splits);
//           I = cPZ.support_function_range(d, method);
//           I = cPZ.support_function_range(d, method, splits);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           d - directions (..., n)
//           type - which end of the values:
//             "upper"   the largest value
//             "lower"   the least value
//           method - how the image is bounded:
//             "conZonotope"   linear programs over the constrained zonotope around it
//             "interval"      its zonotope on the factor domain that the constraints leave
//             "split"         the largest "interval" of its pieces after `splits` halvings
//             "quadProg"      a convex quadratic program, the constraints by multipliers
//           splits - the halvings of "split", a nonnegative integer; optional, default 8
//
// Outputs:
//           rho - upper bounds of the largest values, or lower bounds of the least ones (...)
//           I - the interval (..., 1) of both; empty for the empty set
//
// Guarantee: outer
//
// See also: interval, ContSet::support_function

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_poly_zono/methods.h"
#include "cora/sets/interval/interval.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/cont_set/private/priv_direction_bounds.h"

#include <functional>
#include <limits>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The upper bound of the method along one direction; -Inf for the empty set.
std::function<double(const Tensor &)> aux_bound(const ConPolyZono &S, const std::string &method,
                                                int splits) {
    return [&S, method, splits](const Tensor &d) {
        const Interval range = methods::con_poly_zono_support_function().call(method, S, d, splits);
        return range.is_empty() ? -std::numeric_limits<double>::infinity() : range.sup().item();
    };
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the direction, the type, the method or the number of splits is wrong.
void aux_check_inputs(const ConPolyZono &S, const Tensor &d, const std::string &type,
                      const std::string &method, int splits) {
    priv_check_directions(d, S.dim(), type, splits);
    priv_check_range_method(method, methods::con_poly_zono_support_function().has(method));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ConPolyZono::support_function(const Tensor &d, const std::string &type,
                                     const std::string &method, int splits) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, d, type, method, splits);
    }

    // 1. the bound of the method along every direction
    return priv_direction_bounds(d, type, aux_bound(*this, method, splits));
}

Interval ConPolyZono::support_function_range(const Tensor &d, const std::string &method,
                                             int splits) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, d, "upper", method, splits);
    }

    // 1. both ends by the method
    return priv_direction_ranges(d, aux_bound(*this, method, splits));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
