// unite - the smallest box around a box and a box or a point, as CORA's interval.or
//
// Syntax:
//           Interval R = I.unite(I2);   Interval R = I.unite(p);
//
// Inputs:
//           I2 - interval of the dimension of I
//           p - a point, a column (..., n, 1)
//
// Outputs:
//           R - [min(inf, inf2), max(sup, sup2)]; an empty operand returns the other
//
// See also: convex_hull, max

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_broadcastable.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::unite(const Interval &I2) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(I2.dim() == dim(), Error::dimension_mismatch, [&] {
        return "unite: the intervals differ in dimension, " + std::to_string(dim()) + " and " +
               std::to_string(I2.dim());
    });
    // end of input checks ---

    // CORA's convHull_ ends in or: one code path
    return convex_hull(I2);
}

Interval Interval::unite(const Tensor &p) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(priv_fits_elements(p, *this), Error::dimension_mismatch, [&] {
        return "unite: the point must have the shape " + shape_text(elem_shape()) +
               " of the elements of the interval, got the shape " + shape_text(p.shape());
    });
    // end of input checks ---

    return convex_hull(Interval(p, p, elem_rank_, {}));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
