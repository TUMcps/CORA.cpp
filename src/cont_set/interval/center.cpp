// center - the center of a box, as CORA's interval.center
//
// The whole space gives the origin, an empty member NaN (CORA: zeros(n, 0)).
//
// Syntax:
//           Tensor c = I.center();
//
// Inputs:
//           -
//
// Outputs:
//           c - (inf + sup) / 2 elementwise, of the shape of the bounds, NaN where it is infinite
//
// See also: half_width, Zonotope::center

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/center.m
// CORA: matrixSet/@intervalMatrix/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Interval::center() const {
    // check inputs
    InputChecks checks;

    // 1. midpoints
    const Tensor c = (inf_ + sup_) * 0.5;
    // 2. NaN
    const Tensor nan = c.full_like(c.shape(), std::numeric_limits<double>::quiet_NaN());
    // 3. empty: NaN
    if (is_empty()) return nan;
    // 4. infinite midpoints are NaN
    const Tensor finite_or_nan = Tensor::where(c.isinf(), nan, c);
    // 5. a matrix as it is
    if (elem_rank_ != 1) return finite_or_nan;
    // 6. the whole space of a box has the origin as its center (per batch member)
    const double kInf = std::numeric_limits<double>::infinity();
    // 7. everything below
    const Tensor all_below = inf_.equal(inf_.full_like(inf_.shape(), -kInf)).all(-1, true);
    // 8. everything above
    const Tensor all_above = sup_.equal(sup_.full_like(sup_.shape(), kInf)).all(-1, true);
    // 9. the center
    return Tensor::where(all_below.multiply(all_above), c.zeros_like(), finite_or_nan);
}

Tensor Interval::center_impl() const { return center(); }


} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
