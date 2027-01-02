// rdivide - the quotient of Taylor models
//
// A / B is A times the model of 1/B, the expansion of 1/x around the constant term c of B with its
// Lagrange remainder (as the elementary functions, priv_compose). The range of B, with its constant
// term, must exclude 0 (Error::out_of_domain). A model divided by a nonzero number is the product
// with its inverse; a number s divided by B is s times the model of 1/B. A model is a scalar, so
// the matrix quotient (mrdivide) is the same quotient. The models must range over the same
// variables (Error::dimension_mismatch).
//
// Syntax:
//           T = A.rdivide(B);
//           T = A.rdivide(s);
//           T = Taylm::rdivide(s, B);
//
// Inputs:
//           A - a Taylor model
//           B - a Taylor model over the same variables as A whose range excludes 0
//           s - a number, nonzero where it is the divisor (Error::wrong_value)
//
// Outputs:
//           T - the quotient, a model over the variables of A (or of B), an enclosure
//
// Guarantee: outer
//
// See also: times, power
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Dmitry Grebenyuk
// CORA: contSet/@taylm/rdivide.m
// CORA: contSet/@taylm/mrdivide.m
// CORA: contSet/@taylm/private/priv_inverse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_compose.h"

#include <array>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless the divisor B excludes 0 where its expansion is evaluated.
void aux_check_divisor(const Taylm &B) {
    const std::array<double, 2> h = priv_expansion_hull(B);
    if (!(h[0] > 0.0 || h[1] < 0.0)) {
        CORA_FAIL(Error::out_of_domain, "the range [" + std::to_string(h[0]) + ", " +
                                            std::to_string(h[1]) + "] of the divisor holds 0");
    }
}

/// Raises if the inputs of Taylm::rdivide(B) are wrong.
void aux_check_inputs(const Taylm &A, const Taylm &B) {
    if (!(A.num_vars() == B.num_vars())) {
        CORA_FAIL(Error::dimension_mismatch, "the models have " + std::to_string(A.num_vars()) +
                                                 " and " + std::to_string(B.num_vars()) +
                                                 " variables");
    }
    aux_check_divisor(B);
}

/// Raises if the inputs of Taylm::rdivide(s) are wrong.
void aux_check_inputs(double s) {
    if (!(s != 0.0)) {
        CORA_FAIL(Error::wrong_value, std::string("the divisor must not be 0"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::rdivide(const Taylm &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the series of 1/S and its Lagrange remainder
    const auto [series, rest] = priv_compose(S, TaylorFunction::inverse);
    // 2. the product with the model of 1/S
    return times(series.widened(rest));
}

Taylm Taylm::rdivide(double s) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(s);
    }

    // 1. the product with the inverse of the number
    return times(1.0 / s);
}

Taylm Taylm::rdivide(double s, const Taylm &S) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_divisor(S);
    }

    // 1. the series of 1/S and its Lagrange remainder
    const auto [series, rest] = priv_compose(S, TaylorFunction::inverse);
    // 2. the number times the model of 1/S
    return series.widened(rest).times(s);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
