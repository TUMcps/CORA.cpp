// contains - whether a time interval contains a number or another time interval
//
// A number t lies in I if it is between the bounds, or at a closed end up to tol. An interval S
// lies in I if its lower end is at or above the lower end of I and its upper end at or below that
// of I, the bounds compared up to tol, an open end of I not containing a closed end of S. The empty
// interval contains only the empty interval, and every interval contains the empty one.
// Error::wrong_value for a negative tol.
//
// Syntax:
//           in = I.contains(t);
//           in = I.contains(t, tol);
//           in = I.contains(S);
//           in = I.contains(S, tol);
//
// Inputs:
//           I - a time interval
//           t - a time
//           S - a time interval
//           tol - how far apart bounds may be to count as equal, nonnegative; default: the
//             repository tolerance
//
// Outputs:
//           in - whether t, or S, lies in I
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/stl_interval.h"

#include "cora/global/within_tol.h"

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::contains are wrong.
void aux_check_inputs(const Tol &tol) { check_tol(tol, "contains"); }

} // namespace


// ===========================================  MAIN  =========================================== //

bool StlInterval::contains(double t, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. tolerance
    const double tl = resolve_tol(tol);

    // 2. the empty interval contains nothing
    if (empty_) {
        return false;
    }
    // 3. inside or at a closed end
    return (lower_ < t && t < upper_) || (lc_ && within_tol(lower_, t, tl)) ||
           (rc_ && within_tol(upper_, t, tl));
}

bool StlInterval::contains(const StlInterval &S, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. tolerance
    const double tl = resolve_tol(tol);

    // 2. the empty interval contains only the empty one
    if (empty_) {
        return S.empty_;
    }
    // 3. the empty interval is contained
    if (S.empty_) {
        return true;
    }
    // 4. the upper end is included
    const bool upper_included =
        upper_ > S.upper_ || (within_tol(upper_, S.upper_, tl) && (rc_ || !S.rc_));
    // 5. the lower end is included
    const bool lower_included =
        lower_ < S.lower_ || (within_tol(lower_, S.lower_, tl) && (lc_ || !S.lc_));
    // 6. both ends are included
    return lower_included && upper_included;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
