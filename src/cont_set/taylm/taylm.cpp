// taylm - the constructors of Taylm
//
// A box gives one variable per coordinate (mid + rad a), a zonotope one variable per generator.
// The models of one call share the variables, so that x - x is 0 and not an interval.
//
// Syntax:
//           c = Taylm::constant(value, vars, max_order);
//
// Inputs:
//           I - a bounded box (n, 1)
//           Z - a zonotope
//           max_order - the degree of the polynomial
//
// Outputs:
//           x - one model per coordinate
//
// See also: evaluate, interval
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.
//    [2] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/taylm.m
// CORA: contSet/@taylm/dim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"
#include "cont_set/taylm/private/priv_check_order.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::constant are wrong.
void aux_check_inputs(int64_t vars, int max_order) {
    priv_check_order(max_order, "Taylm::constant");
    if (!(vars >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("Taylm::constant: the number of variables must be nonnegative"));
    }
}

/// Raises if the inputs of Taylm::from_range are wrong.
void aux_check_inputs(double lo, double hi) {
    if (!(lo <= hi)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("Taylm::from_range: the lower bound must not exceed the upper one"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::constant(double c, int64_t vars, int max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(vars, max_order);
    }

    // 1. a model without terms
    Taylm t(vars, max_order);
    // 2. the constant term, unless it is zero
    if (c != 0.0) {
        t.terms_[Monomial(std::size_t(vars), 0)] = c;
    }
    // 3. the model
    return t;
}

Taylm Taylm::from_range(double lo, double hi, int64_t vars, int max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(lo, hi);
    }

    // 1. the midpoint is exact, the half-width is the remainder
    Taylm t = constant(0.5 * (lo + hi), vars, max_order);
    // 2. the lower end of the remainder
    t.rem_lo_ = -0.5 * (hi - lo);
    // 3. the upper end
    t.rem_hi_ = 0.5 * (hi - lo);
    // 4. the model
    return t;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
