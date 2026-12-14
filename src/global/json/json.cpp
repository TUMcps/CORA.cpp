// json - a JSON value: null, a boolean, a number, a string, an array or an object
//
// The constructors of the values that need more than a field: a double, written with the fewest
// digits that read back the same (std::to_chars); NaN and the infinities, which JSON has no number
// for, raise Error::wrong_value. An empty array and an empty object are the named constructors.
//
// Syntax:
//           j = Json(x);
//           j = Json::array();
//           j = Json::object();
//
// Inputs:
//           x - a finite double
//
// Outputs:
//           j - the value
//
// See also: parse, dump, basic

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB reads JSON with jsondecode; the library needs its own for C++.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/error.h"

#include <array>
#include <charconv>
#include <cmath>
#include <system_error>

namespace cora {


// ===========================================  MAIN  =========================================== //

Json::Json(double x) : kind(Kind::number) {
    // 1. a finite number only
    if (!std::isfinite(x)) {
        CORA_FAIL(Error::wrong_value, "JSON has no number for NaN or an infinity");
    }
    // 2. the shortest text that reads back as the same double
    std::array<char, 32> buffer{};
    const auto [end, error] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), x);
    text.assign(buffer.data(), error == std::errc() ? end : buffer.data());
}

Json Json::array() {
    // 1. result: an array without elements
    Json j;
    j.kind = Kind::array;
    return j;
}

Json Json::object() {
    // 1. result: an object without members
    Json j;
    j.kind = Kind::object;
    return j;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
