// maximum_time - the latest time a formula looks at
//
// Along each path of the formula the delays and the window ends add up: next adds its delay,
// finally and globally add the end of the window to the latest time of the operand, until and
// release to the larger of the two operands; ~ passes the time on, & and | take the larger operand,
// a comparison is at the time reached.
//
//           t = max over the paths of the sum of the window ends and delays
//
// Syntax:
//           t = phi.maximum_time();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           t - the latest time
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/maximumTime.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <algorithm>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// aux_recursive(obj, time): the latest time below the node, the time already passed being time.
double aux_latest(const Stl &phi, double time) {
    const StlKind k = phi.kind();
    // the operators that move the time on
    if (k == StlKind::next) {
        return aux_latest(phi.lhs(), phi.from() + time);
    }
    if (k == StlKind::not_) {
        return aux_latest(phi.lhs(), time);
    }
    if (k == StlKind::and_ || k == StlKind::or_) {
        return std::max(aux_latest(phi.lhs(), time), aux_latest(phi.rhs(), time));
    }
    if (k == StlKind::finally || k == StlKind::globally) {
        return phi.to() + aux_latest(phi.lhs(), time);
    }
    if (k == StlKind::until || k == StlKind::release) {
        return phi.to() + std::max(aux_latest(phi.lhs(), time), aux_latest(phi.rhs(), time));
    }
    return time;
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Stl::maximum_time() const {
    // check inputs
    InputChecks checks;

    // 1. the latest time in the formula
    return aux_latest(*this, 0.0);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
