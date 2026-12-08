// representsa - whether a time interval is a set of a given type
//
// A time interval of two closed ends represents a point if its radius is within tol of 0 and the
// origin if both bounds are within tol of 0; one with an open end or the empty interval is neither.
// Every interval is a "stlInterval", and only the empty one is an "emptySet". Error::not_supported
// for another type, Error::wrong_value for a negative tol.
//
// Syntax:
//           is = I.representsa(type);
//           is = I.representsa(type, tol);
//
// Inputs:
//           I - a time interval
//           type - the set type to test for:
//             "emptySet"      the empty interval
//             "stlInterval"   every interval
//             "point"         a closed interval of radius within tol of 0
//             "origin"        a closed interval with both bounds within tol of 0
//           tol - what counts as zero, nonnegative; optional, default: the repository tolerance
//
// Outputs:
//           is - whether I represents that type
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/stl_interval.h"

#include "cora/global/within_tol.h"

#include <cmath>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::representsa are wrong.
void aux_check_inputs(const Tol &tol, const std::string &type) {
    check_tol(tol, "representsa");
    if (!(type == "emptySet" || type == "stlInterval" || type == "point" || type == "origin")) {
        CORA_FAIL(Error::not_supported, "representsa: the type '" + type + "' is not supported");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// CORA forwards the other types to the closed Interval; those are Error::not_supported here.
bool StlInterval::representsa(const std::string &type, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, type);
    }

    // 1. tolerance
    const double tl = resolve_tol(tol);
    // 2. empty set: if there is none
    if (type == "emptySet") {
        return empty_;
    }
    // 3. the interval is one
    if (type == "stlInterval") {
        return true;
    }


    // 4. empty or half-open: no closed set
    if (empty_ || !(lc_ && rc_)) {
        return false; // a half-open interval is not a closed set
    }
    // 5. origin: both bounds at zero
    if (type == "origin") {
        return within_tol(lower_, 0.0, tl) && within_tol(upper_, 0.0, tl);
    }
    // 6. point: a zero width
    return !std::isinf(upper_) && within_tol((upper_ - lower_) / 2, 0.0, tl);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
