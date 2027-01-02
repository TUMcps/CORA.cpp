// support_function - the least and the largest value of a linear function over the set
//
// Without a method the support function of the enclosing zonotope in the direction d: the product
// d'c plus the sum of the absolute values of d' times the generators, an upper bound of the one of
// the polynomial zonotope. The methods bound the image of the set on the line. "globOpt" and
// "quadProg" are Error::not_supported.
//
// Syntax:
//           v = pZ.support_function(d);
//           v = pZ.support_function(d, type, method);
//           v = pZ.support_function(d, type, method, splits);
//           I = pZ.support_function_range(d, method);
//           I = pZ.support_function_range(d, method, splits);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           d - the directions (..., n)
//           type - which end of the values:
//             "upper"   the largest value
//             "lower"   the least value
//           method - how the image is bounded:
//             "interval"    the enclosing zonotope
//             "split"       its largest bound over the pieces after `splits` halvings
//             "bnb"         branch and bound on a Taylor model
//             "bnbAdv"      the same with the advanced splitting
//             "bernstein"   the Bernstein form of the Taylor model
//           splits - the halvings of "split", a nonnegative integer; optional, default 8
//
// Outputs:
//           v - upper bounds of the largest values, or lower bounds of the least ones (...)
//           I - the interval (..., 1) of both
//
// See also: zonotope, interval, ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/methods.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/cont_set/private/priv_direction_bounds.h"
#include "sets/poly_zonotope/private/priv.h"

#include <functional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The upper bound of the method along one direction; "quadProg" is the program of
/// priv_quadratic_bound.
std::function<double(const Tensor &)> aux_bound(const PolyZonotope &S, const std::string &method,
                                                int splits) {
    return [&S, method, splits](const Tensor &d) {
        return method == "quadProg"
                   ? priv_quadratic_bound(S, d)
                   : methods::poly_zonotope_support_function().call(method, S, d, splits);
    };
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the direction, the type, the method or the number of splits is wrong.
void aux_check_inputs(const PolyZonotope &S, const Tensor &d, const std::string &type,
                      const std::string &method, int splits) {
    priv_check_directions(d, S.dim(), type, splits);
    if (method == "globOpt") {
        CORA_FAIL(Error::not_supported, "the method 'globOpt' is not supported; use 'interval', "
                                        "'split', 'bnb', 'bnbAdv', 'bernstein' or 'quadProg'");
    }
    if (method != "quadProg") {
        priv_check_bound_method(method);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor PolyZonotope::support_function_impl(const Tensor &d) const {
    // 1. via the zonotope
    return priv_zonotope(*this).support_function(d);
}

Tensor PolyZonotope::support_function(const Tensor &d, const std::string &type,
                                      const std::string &method, int splits) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, d, type, method, splits);
    }

    // 1. the bound of the method along every direction
    return priv_direction_bounds(d, type, aux_bound(*this, method, splits));
}

Interval PolyZonotope::support_function_range(const Tensor &d, const std::string &method,
                                              int splits) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, d, "upper", method, splits);
        priv_check_bound_method(method);
    }

    // 1. both ends by the method
    return priv_direction_ranges(d, aux_bound(*this, method, splits));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
