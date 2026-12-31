// times - the entrywise product of an interval with an interval or with numbers
//
// The bounds are the hull of the four products of the bounds; a corner 0 times Inf counts as 0. For
// numbers the two corners coincide. The operands broadcast; shapes that do not are
// Error::dimension_mismatch. Nothing rounds outward.
//
// Syntax:
//           R = I.times(I2);
//           R = I.times(factor);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           I2 - an interval whose bounds broadcast with those of I
//           factor - the numbers (batch..., elem...) that broadcast with the bounds of I; a 1 x 1
//             factor is a scalar
//
// Outputs:
//           R - the interval of the products with bounds of the broadcast shape
//
// See also: prod, rdivide, linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/times.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/interval/private/priv_broadcastable.h"
#include "sets/interval/private/priv_times.h"

#include <algorithm>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::times are wrong.
void aux_check_inputs(const Tensor &inf, const Interval &I2) {
    if (!(priv_broadcastable(inf.shape(), I2.inf().shape()))) {
        CORA_FAIL(Error::dimension_mismatch, "the shapes " + shape_text(inf.shape()) + " and " +
                                                 shape_text(I2.inf().shape()) +
                                                 " do not broadcast");
    }
}

/// Raises if the inputs of Interval::times are wrong.
void aux_check_inputs(const Tensor &inf, const Tensor &factor) {
    if (!(priv_broadcastable(inf.shape(), factor.shape()))) {
        CORA_FAIL(Error::dimension_mismatch, "the shapes " + shape_text(inf.shape()) + " and " +
                                                 shape_text(factor.shape()) + " do not broadcast");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::times(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(inf_, I2);
    }

    // 1. the products
    const auto [lo, hi] = priv_times(inf_, sup_, I2.inf(), I2.sup());
    // 2. the interval
    return {lo, hi, std::max(elem_rank_, I2.elem_rank_), empty_.either(I2.empty_)};
}

Interval Interval::times(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(inf_, broadcast_operand(p));
    }

    // 1. factors with the axes of the elements
    const Tensor factor = broadcast_operand(p);

    // 2. the products
    const auto [lo, hi] = priv_times(inf_, sup_, factor, factor);
    // 3. the interval
    return with(lo, hi);
}

Set Interval::times_impl(const Tensor &factor) const { return times(factor); }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
