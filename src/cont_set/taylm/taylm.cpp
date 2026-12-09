// taylm - the constructors of a Taylor model, checked
//
//           T = {sum_m c_m a^m + r | a_i in [-1, 1], r in [rl, ru]}
//
// The constant and the range models have no dependency on the variables; the models of an interval
// or a zonotope make the variables of their coordinates, which the models of one call share, so
// that
// x - x is 0 and not an interval. The remainder is zero unless a range gives one.
//
// Syntax:
//           Taylm T = Taylm::constant(c, vars);
//           Taylm T = Taylm::constant(c, vars, max_order);
//           Taylm T = Taylm::from_range(lo, hi, vars);
//           Taylm T = Taylm::from_range(lo, hi, vars, max_order);
//           x = Taylm::from_interval(I);
//           x = Taylm::from_interval(I, max_order);
//           x = Taylm::from_zonotope(Z);
//           x = Taylm::from_zonotope(Z, max_order);
//           x = Taylm::from_zonotope_and_box(Z, U);
//           x = Taylm::from_zonotope_and_box(Z, U, max_order);
//
// Inputs:
//           c - the constant value
//           lo - the lower end of the range of from_range
//           hi - the upper end of the range of from_range, not below lo (Error::wrong_value)
//           vars - the number of variables a_1, ..., a_vars, nonnegative (Error::wrong_value)
//           I - a bounded interval of dimension n, not empty and not a batch (Error::wrong_value)
//           Z - a zonotope of dimension n with p generators, not a batch (Error::wrong_value)
//           U - a bounded interval of dimension m, as I
//           max_order - the highest degree of the polynomial part, at least 1 (Error::wrong_value);
//             default 6
//
// Outputs:
//           T - the model of the constant c, or the model of the range [lo, hi]: the midpoint as
//             the constant and the half-width as the remainder, without dependency on the variables
//           x - one model per coordinate: the center and the radius times a variable for an
//             interval (one variable per coordinate), the center and the generators times their
//             variables for a zonotope (one variable per generator); with U, the models of Z
//             followed by those of U over the p + m variables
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
// Reviewed:      08-December-2026 (Tobias Ladner)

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
