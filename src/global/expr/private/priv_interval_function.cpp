// priv_interval_function - the range of an elementary function by Interval
//
// See also: priv_interval_function.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_interval_function.h"

#include "cora/global/expr.h"
#include "cora/sets/interval/interval.h"

#include <cmath>

using namespace cora::sets;

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// The range of an elementary function over the range a, by the interval operation of Interval
/// (so the domain checks, the monotone branches and the oracle-checked rounding are its).
Range priv_interval_function(Interval (Interval::*function)() const, const Range &a) {
    // 1. the function of the interval with the bounds of the range
    const Interval R = (Interval(a.lo, a.hi).*function)();
    // 2. its bounds as a range
    return {R.inf(), R.sup()};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
