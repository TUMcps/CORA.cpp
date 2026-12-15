// interval - the range of a Taylor model
//
// The bounds of the model over its variables, by one of five methods. "int" adds the remainder
// and, monomial by monomial, the coefficient times the bound of the monomial over [-1, 1]^k: [0, 1]
// for even exponents, [-1, 1] otherwise; the bounds do not cancel between monomials, so a - a^2 is
// bounded by [-2, 1]. "bnb" refines the bounds of the polynomial part by branch and bound over
// boxes of the variables, "bnbAdv" by branch and bound on the models re-expanded on the boxes,
// "linQuad" by the dominance of the linear and the quadratic part, and "bernstein" takes the range
// of the Bernstein coefficients. All enclose the range; the four refinements need a model with
// finite coefficients and remainder, and "bnb", "bnbAdv" and "linQuad" stop at the precision eps.
//
// Syntax:
//           [lo, hi] = T.bounds();
//           I = T.interval();
//           I = T.interval(method);
//           I = T.interval(method, eps);
//
// Inputs:
//           T - a Taylor model
//           method - how the range is bounded (optional):
//             "int" (default)   the bounds of the monomials
//             "bnb"             branch and bound on the polynomial part
//             "bnbAdv"          branch and bound on the re-expanded models
//             "linQuad"         linear and quadratic dominance on the re-expanded models
//             "bernstein"       the range of the Bernstein coefficients
//           eps - the precision of "bnb" (relative), "bnbAdv" and "linQuad" (absolute), positive;
//             optional, default: 1e-3
//
// Outputs:
//           lo - the lower bound of the range
//           hi - the upper bound of the range
//           I - the interval [lo, hi], of dimension 1
//
// Guarantee: outer
//
// See also: evaluate, reexpand
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.
//    [2] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.
//    [3] K. Makino, M. Berz. "Verified global optimization with Taylor model-based range
//        bounders", Transactions on Computers, 2005.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_opt.h"

#include <array>
#include <cmath>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bounds of T by the method.
std::array<double, 2> aux_bounds(const Taylm &T, const std::string &method, double eps) {
    // the monomial bounds, and those of a model without variables or terms for every method
    if (method == "int" || T.num_vars() == 0 || T.get_coef().empty()) {
        return T.bounds();
    }
    if (method == "bnb") {
        return priv_opt_bnb(T, eps);
    }
    if (method == "bnbAdv") {
        return priv_opt_bnb_adv(T, eps);
    }
    if (method == "linQuad") {
        return priv_opt_lin_quad(T, eps);
    }
    if (method == "bernstein") {
        return priv_opt_bernstein(T);
    }
    CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::interval are wrong.
void aux_check_inputs(const Taylm &T, const std::string &method, double eps) {
    if (!(method == "int" || method == "bnb" || method == "bnbAdv" || method == "linQuad" ||
          method == "bernstein")) {
        CORA_FAIL(Error::wrong_value, "method must be 'int', 'bnb', 'bnbAdv', 'linQuad' or "
                                      "'bernstein', got '" +
                                          method + "'");
    }
    if (!(eps > 0.0)) {
        CORA_FAIL(Error::wrong_value, "eps must be positive, got " + std::to_string(eps));
    }
    // the refinements loop until the bounds settle, which infinite ones do not
    bool finite = std::isfinite(T.remainder()[0]) && std::isfinite(T.remainder()[1]);
    for (const auto &term : T.get_coef()) {
        finite = finite && std::isfinite(term.second);
    }
    if (!(method == "int" || finite)) {
        CORA_FAIL(Error::wrong_value, "method '" + method + "' needs a finite model");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::array<double, 2> Taylm::bounds() const {
    // check inputs
    InputChecks checks;

    // 1. the bounds of the polynomial part
    const std::array<double, 2> p = polynomial_bounds();
    // 2. the remainder widens them
    return {rem_lo_ + p[0], rem_hi_ + p[1]};
}

CORA_FROM_NUMBERS Interval Taylm::interval(const std::string &method, double eps) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, eps);
    }

    // 1. the bounds by the method
    const std::array<double, 2> b = aux_bounds(*this, method, eps);
    // 2. the interval of the bounds
    return {Tensor::from_data({b[0]}, {1}), Tensor::from_data({b[1]}, {1})};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
