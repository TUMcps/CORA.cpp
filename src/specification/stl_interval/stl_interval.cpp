// stl_interval - the constructors of a time interval, checked
//
//           I = {t | lb <= t <= ub}, the ends included where closed
//
// The times a signal temporal logic operator looks at: a subset of the non-negative reals with each
// end open or closed, or empty. A NaN bound or a lower bound below 0 is
// Error::wrong_input_in_constructor. The bounds are doubles; the operations keep the lower bound at
// least 0 (they clamp it or refuse a result below 0).
//
// Syntax:
//           StlInterval I;
//           StlInterval I(x);
//           StlInterval I(lb, ub);
//           StlInterval I(lb, ub, closed);
//           StlInterval I(lb, ub, lc, rc);
//           StlInterval I(J);
//           StlInterval I = StlInterval::empty();
//           StlInterval I = StlInterval::empty(n);
//
// Inputs:
//           x - the time of a point interval [x, x], non-negative
//           lb - the lower bound, non-negative, not NaN
//           ub - the upper bound, not NaN; it may be infinite
//           closed - whether both ends are closed (default: true)
//           lc - whether the lower end is closed
//           rc - whether the upper end is closed; an infinite upper end is open whatever rc says
//           n - the dimension, which is 1 (Error::wrong_value otherwise)
//           J - a single interval of dimension 1 (Error::wrong_value otherwise)
//
// Outputs:
//           I - the interval; the empty one for no argument, for lb > ub, for lb == ub with an open
//             end and for an infinite lb
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/stlInterval.m
// CORA: contSet/@interval/stlInterval.m
// CORALean: Specification/STLInterval/STLInterval.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"

#include <cmath>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::StlInterval are wrong.
void aux_check_inputs(double lb, double ub) {
    if (!(!std::isnan(lb) && !std::isnan(ub))) {
        CORA_FAIL(Error::wrong_input_in_constructor, std::string("the bounds must not be NaN"));
    }
    if (!(lb >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the lower bound must be non-negative"));
    }
}


/// Raises if the interval of the conversion is not a single one-dimensional interval.
void aux_check_interval(const sets::Interval &J) {
    if (!(J.elem_rank() == 1 && J.dim() == 1 && J.inf().numel() == 1)) {
        CORA_FAIL(Error::wrong_value, std::string("the interval must be one-dimensional"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlInterval::StlInterval(double lb, double ub, bool lc, bool rc) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(lb, ub);
    }

    // 1. an infinite lower bound or no points leave the empty interval
    if (std::isinf(lb) || lb > ub || (lb == ub && !(lc && rc))) {
        return;
    }
    // 2. lower bound
    lower_ = lb;
    // 3. upper bound
    upper_ = ub;
    // 4. closed at the lower end
    lc_ = lc;
    // 5. closed at the upper end unless infinite
    rc_ = std::isinf(ub) ? false : rc;
    // 6. not empty
    empty_ = false;
}

StlInterval::StlInterval(const sets::Interval &J) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_interval(J);
    }

    // 1. a regular interval is closed
    *this = StlInterval(J.inf().item(), J.sup().item(), true, true);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
