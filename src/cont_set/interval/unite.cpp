// unite - the tightest interval enclosure of an interval and an interval or a point
//
// The union is [min(inf, inf2), max(sup, sup2)], the convex hull; an empty operand returns the
// other. A point p is the interval [p, p].
//
// Syntax:
//           R = I.unite(I2);
//           R = I.unite(p);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           I2 - an interval of the dimension of I (Error::dimension_mismatch otherwise)
//           p - a point of the shape of the elements, (n) for an interval and (r, c) for an
//             interval matrix (Error::dimension_mismatch otherwise)
//
// Outputs:
//           R - the interval with bounds (batch..., elem...)
//
// See also: convex_hull, max

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_broadcastable.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::unite are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "unite: the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

/// Raises if the inputs of Interval::unite are wrong.
void aux_check_inputs(const Interval &self, const Tensor &p) {
    if (!(priv_fits_elements(p, self))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "unite: the point must have the shape " + shape_text(self.elem_shape()) +
                      " of the elements of the interval, got the shape " + shape_text(p.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::unite(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2);
    }

    // 1. the union of two intervals is their convex hull: one code path
    return convex_hull(I2);
}

Interval Interval::unite(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. the hull with the point
    return convex_hull(Interval(p, p, elem_rank_, {}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
