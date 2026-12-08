// minimum_time - the earliest time a formula looks at
//
// next adds its delay, finally and globally their window start (without looking inside), ~ passes
// the time on, & and | take the smaller operand, and until, release and a comparison are at the
// time reached (the start of the window of an until is not added).
//
//           t = min over the paths of the sum of the delays and the window starts
//
// Syntax:
//           t = phi.minimum_time();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           t - the earliest time
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/minimumTime.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <algorithm>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// aux_recursive(obj, time): the earliest time below the node, the time already passed being time.
double aux_earliest(const Stl &phi, double time) {
    const StlKind k = phi.kind();
    // the operators that move the time on
    if (k == StlKind::next) {
        return aux_earliest(phi.lhs(), phi.from() + time);
    }
    if (k == StlKind::not_) {
        return aux_earliest(phi.lhs(), time);
    }
    if (k == StlKind::and_ || k == StlKind::or_) {
        return std::min(aux_earliest(phi.lhs(), time), aux_earliest(phi.rhs(), time));
    }
    if (k == StlKind::finally || k == StlKind::globally) {
        return phi.from() + time;
    }
    return time;
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Stl::minimum_time() const {
    // check inputs
    InputChecks checks;

    // 1. the earliest time in the formula
    return aux_earliest(*this, 0.0);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
