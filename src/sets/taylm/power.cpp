// power - the power of a Taylor model by an integer or a multiple of 1/2
//
// The power x^n is built by repeated products (squaring), so the dependency of the factors stays:
// (a - a)^2 is 0 up to the remainder. n = 0 gives the constant 1. A negative power is a power of
// the model of 1 / x, a half-integer one a power of sqrt(x) (of sqrt(1 / x) if negative).
//
// Syntax:
//           T = A.power(n);
//           T = A.power(exponent);
//
// Inputs:
//           A - a Taylor model; its range excludes 0 for a negative power and is positive for a
//             half-integer one
//           n - the power
//           exponent - a multiple of 1/2 (Error::not_supported otherwise)
//
// Outputs:
//           T - the model of the power, over the variables of A, an enclosure
//
// See also: times, rdivide, sqrt
//
// References: none (the powers are repeated products)

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/power.m
// CORA: contSet/@taylm/mpower.m
// CORA: contSet/@taylm/private/priv_inverse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::power are wrong.
void aux_check_inputs(double exponent) {
    const double twice = 2 * exponent;
    if (!(std::isfinite(exponent) && twice == std::floor(twice) && std::abs(twice) <= 1e6)) {
        CORA_FAIL(Error::not_supported,
                  "the exponent must be a multiple of 1/2, got " + std::to_string(exponent));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::power(int n) const {
    // check inputs
    InputChecks checks;

    // 1. a negative power is a power of the inverse
    Taylm result = constant(1.0, vars_, max_order_);
    Taylm base = n < 0 ? rdivide(1.0, *this) : *this;
    // 2. binary exponentiation, one multiplication per bit
    for (int64_t k = std::abs(int64_t(n)); k > 0; k >>= 1) {
        if (k & 1) {
            result = result.times(base);
        }
        if (k > 1) {
            base = base.times(base);
        }
    }
    // 3. the power
    return result;
}

Taylm Taylm::power(double exponent) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(exponent);
    }

    // 1. an integer
    if (exponent == std::floor(exponent)) {
        return power(int(exponent));
    }
    // 2. else the power of the root; a negative one of the root of the inverse
    const Taylm root = exponent < 0 ? rdivide(1.0, *this).sqrt() : sqrt();
    return root.power(int(std::abs(2 * exponent)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
