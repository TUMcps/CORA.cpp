// round - the bounds of a box rounded to digits decimals, as CORA's interval.round
//
// Halves go away from zero, computed as round(x 10^digits) / 10^digits. The hull of the rounded
// images, which is not a superset of I.
//
// Syntax:
//           Interval R = I.round();
//           Interval R = I.round(digits);
//           Interval R = I.round(digits, type);
//
// Inputs:
//           digits - the number of decimals, 0 (default) or more
//           type - "decimals" (default); "significant" is refused (Error::not_supported)
//
// Outputs:
//           R - [round(inf), round(sup)]: each bound to the nearest multiple of 10^-digits
//
// See also: sign, Tensor::round

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/round.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

#include <cmath>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::round are wrong.
void aux_check_inputs(int64_t digits, const std::string &type) {
    if (!(digits >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "round: the number of digits must be nonnegative, got " + std::to_string(digits));
    }
    if (!(type == "decimals" || type == "significant")) {
        CORA_FAIL(Error::wrong_value,
                  "round: the type must be 'decimals' or 'significant', got '" + type + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::round(int64_t digits, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(digits, type);
    }

    // 1. the type significant is not supported
    if (type == "significant") {
        CORA_FAIL(Error::not_supported, "round: the type 'significant' is not supported");
    }
    // 2. no digits
    if (digits == 0) {
        return with(inf_.round(), sup_.round());
    }
    // 3. the scale
    const double scale = std::pow(10.0, static_cast<double>(digits));
    // 4. rounded at the scale
    return with((inf_ * scale).round() / scale, (sup_ * scale).round() / scale);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
