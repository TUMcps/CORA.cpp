// unite - the smallest box around a box and a box or a point, as CORA's interval.or
//
// Syntax:
//           Interval R = I.unite(I2);
//           Interval R = I.unite(p);
//
// Inputs:
//           I2 - interval of the dimension of I
//           p - a point, a column (..., n, 1)
//
// Outputs:
//           R - [min(inf, inf2), max(sup, sup2)]; an empty operand returns the other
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
#include "global/format.h"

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

    // 1. CORA's convHull_ ends in or: one code path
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
