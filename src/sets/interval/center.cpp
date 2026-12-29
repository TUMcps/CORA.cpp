// center - the center of an interval
//
// The center of each entry is (inf + sup) / 2; it is NaN where that is infinite or the member is
// empty. The center of the whole space (every bound infinite) is the origin, for an interval.
//
// Syntax:
//           c = I.center();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           c - the center (batch..., elem...), of the shape of the bounds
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

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <limits>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Where the interval is the whole space (per batch member, kept as an axis): its center is the
/// origin.
Tensor aux_whole_space(const Tensor &inf, const Tensor &sup) {
    const double kInf = std::numeric_limits<double>::infinity();
    const Tensor all_below = inf.equal(inf.full_like(inf.shape(), -kInf)).all(-1, true);
    const Tensor all_above = sup.equal(sup.full_like(sup.shape(), kInf)).all(-1, true);
    return all_below.multiply(all_above);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Interval::center() const {
    // check inputs
    InputChecks checks;

    // 1. midpoints, of the halves where the sum of two finite bounds overflows
    const Tensor sum = (inf_ + sup_) * 0.5;
    const Tensor c = Tensor::where(sum.isinf(), inf_ * 0.5 + sup_ * 0.5, sum);
    // 2. NaN
    const Tensor nan = c.full_like(c.shape(), std::numeric_limits<double>::quiet_NaN());
    // 3. empty: NaN
    if (is_empty()) {
        return nan;
    }
    // 4. infinite midpoints are NaN
    const Tensor finite_or_nan = Tensor::where(c.isinf(), nan, c);
    // 5. a matrix as it is
    if (elem_rank_ != 1) {
        return finite_or_nan;
    }
    // 6. the whole space of an interval has the origin as its center
    return Tensor::where(aux_whole_space(inf_, sup_), c.zeros_like(), finite_or_nan);
}

Tensor Interval::center_impl() const { return center(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
