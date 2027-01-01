// round - the bounds of an interval rounded to a number of decimals
//
// Each bound is rounded to the nearest multiple of 10^-digits, as round(x 10^digits) / 10^digits
// (the rounding of Tensor::round). The result need not contain the interval.
//
// Syntax:
//           R = I.round();
//           R = I.round(digits);
//           R = I.round(digits, type);
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//           digits - the number of decimals, 0 or more (Error::wrong_value); optional, default 0
//           type - what is counted (optional):
//             "decimals" (default)   digits after the decimal point
//             "significant"          significant digits of every bound (digits >= 1)
//
// Outputs:
//           R - the interval [round(inf), round(sup)] with bounds (batch..., elem...)
//
// See also: sign, Tensor::round

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/round.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::round are wrong.
void aux_check_inputs(int64_t digits, const std::string &type) {
    if (!(digits >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the number of digits must be nonnegative, got " + std::to_string(digits));
    }
    if (!(type == "decimals" || type == "significant")) {
        CORA_FAIL(Error::wrong_value,
                  "the type must be 'decimals' or 'significant', got '" + type + "'");
    }
    if (type == "significant" && digits == 0) {
        CORA_FAIL(Error::wrong_value, "significant rounding needs at least one digit");
    }
}


// Rounding ----------------------------------------------------------------------------------------

/// The entries of T rounded to the given number of significant digits; 0 and infinities stay.
Tensor aux_significant(const Tensor &T, int64_t digits) {
    std::vector<double> x = T.data();
    for (double &v : x) {
        // a double has no more than 17 digits
        if (v == 0 || !std::isfinite(v) || digits >= 17) {
            continue;
        }
        const double shift = double(digits - 1) - std::floor(std::log10(std::abs(v)));
        // two factors of |shift|, so that neither power of ten overflows
        const double e = std::abs(shift), a = std::pow(10.0, std::floor(e / 2)),
                     b = std::pow(10.0, e) / a;
        v = shift >= 0 ? std::round(v * a * b) / b / a : std::round(v / a / b) * b * a;
    }
    return Tensor::like(T, x, T.shape());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::round(int64_t digits, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(digits, type);
    }

    // 1. significant digits, one by one: a rounding to nearest, as "decimals"
    if (type == "significant") {
        return with(aux_significant(inf_, digits), aux_significant(sup_, digits));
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
