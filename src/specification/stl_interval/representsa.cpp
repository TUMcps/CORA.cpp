// representsa - whether a time interval is a set of the given type
//
// Syntax:
//           bool is = I.representsa("point");
//           bool is = I.representsa("point", tol);
//
// Inputs:
//           type - the set type
//           tol - the tolerance
//
// Outputs:
//           is - whether it represents that type
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

#include "cora/global/within_tol.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::representsa are wrong.
void aux_check_inputs(const Tol &tol) { check_tol(tol, "representsa"); }

/// Raises if the inputs of StlInterval::representsa are wrong.
void aux_check_late(const std::string &type) {
    if (!(type == "point" || type == "origin"))
        CORA_FAIL(Error::not_supported, "representsa: the type '" + type + "' is not supported");
}

} // namespace


// ===========================================  MAIN  =========================================== //

// CORA forwards the other types to the closed Interval; those are Error::not_supported here.
bool StlInterval::representsa(const std::string &type, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(tol);

    const double tl = resolve_tol(tol);
    if (type == "emptySet") return empty_;
    if (type == "stlInterval") return true;

    if (checks.on()) aux_check_late(type);

    if (empty_) return false;
    if (!(lc_ && rc_)) return false; // a half-open interval is not a closed set
    if (type == "origin") return within_tol(lower_, 0.0, tl) && within_tol(upper_, 0.0, tl);
    return !std::isinf(upper_) && within_tol((upper_ - lower_) / 2, 0.0, tl);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
