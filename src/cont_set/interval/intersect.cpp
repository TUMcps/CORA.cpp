// intersect - the intersection of two boxes, as CORA's interval.and_
//
// For a gap in (0, eps] the bounds are ordered; else the empty interval (bounds without columns).
// For a batch all members must agree on whether they are empty.
//
// Syntax:
//           Interval R = I.intersect(I2);
//
// Inputs:
//           I2 - interval of the dimension of I
//
// Outputs:
//           R - [max(inf, inf2), min(sup, sup2)] if the gap of the bounds is at most eps
//
// See also: plus, contains

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_empty.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <limits>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::intersect are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    if (!(I2.dim() == self.dim()))
        CORA_FAIL(Error::dimension_mismatch, "intersect: the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
}

/// Raises if the inputs of Interval::intersect are wrong.
void aux_check_late(const Tensor &meet) {
    if (!(meet.min().item() != 0))
        CORA_FAIL(
            Error::not_supported,
            std::string("intersect: the members of a batch must all meet or all be disjoint"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::intersect(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, I2);

    // 1. an empty operand
    if (is_empty() || I2.is_empty()) return priv_empty(is_empty() ? *this : I2);
    // 2. the bounds of the meet
    const Tensor lb = inf_.maximum(I2.inf()), ub = sup_.minimum(I2.sup());
    // 3. eps
    const double kEps = machine_eps(inf_.dtype());
    // 4. 1 where a member's boxes meet, 0 where they are apart by more than eps
    const Tensor close = (lb - ub).less_equal(lb.full_like(lb.shape(), kEps));
    // 5. whether they meet
    const Tensor meet = elem_rank_ == 1 ? close.all(-1) : close.all(-1).all(-1);
    // 6. apart
    if (meet.max().item() == 0) return priv_empty(*this);

    if (checks.on()) aux_check_late(meet);

    // 7. the intersection
    return {lb.minimum(ub), lb.maximum(ub), elem_rank_, empty_.either(I2.empty_)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
