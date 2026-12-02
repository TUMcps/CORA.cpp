// isequal - whether two time intervals are equal up to a tolerance
//
// Syntax:
//           bool same = I.isequal(J, tol);
//           I == J;
//
// Inputs:
//           other - an interval
//           tol - the tolerance of the bounds
//
// Outputs:
//           same - whether they are equal
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

#include "cora/global/within_tol.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::isequal are wrong.
void aux_check_inputs(const Tol &tol) { check_tol(tol, "isequal"); }

} // namespace


// ===========================================  MAIN  =========================================== //

bool StlInterval::isequal(const StlInterval &other, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(tol);

    const double tl = resolve_tol(tol);

    if (empty_ || other.empty_) return empty_ && other.empty_;
    return within_tol(lower_, other.lower_, tl) && within_tol(upper_, other.upper_, tl) &&
           lc_ == other.lc_ && rc_ == other.rc_;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
