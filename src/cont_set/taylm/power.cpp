// power - the integer power of a Taylor model
//
// The power x^n is built by repeated products (squaring), so the dependency of the factors stays:
// (a - a)^2 is 0 up to the remainder. n = 0 gives the constant 1.
//
// Syntax:
//           T = A.power(n);
//
// Inputs:
//           A - a Taylor model
//           n - the exponent, an integer, n >= 0 (Error::wrong_value otherwise)
//
// Outputs:
//           T - the model of A^n, over the variables of A
//
// See also: times

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/power.m
// CORA: contSet/@taylm/mpower.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::power are wrong.
void aux_check_inputs(int n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "power: the exponent must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::power(int n) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the result and the base to the power of the bit
    Taylm result = constant(1.0, vars_, max_order_), base = *this;
    // 2. binary exponentiation, one multiplication per bit
    for (int k = n; k > 0; k >>= 1) {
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

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
