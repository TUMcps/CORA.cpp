// enlarge - an interval scaled about its center
//
// Each entry [c - r, c + r] of center c and radius r becomes [c - f r, c + f r] with a nonnegative
// factor f. An unbounded entry (r = Inf) becomes (-Inf, Inf) for f > 1, stays as it is for f = 1,
// and for f < 1 the function raises Error::not_supported.
//
// Syntax:
//           R = I.enlarge(factor);
//           R = I.enlarge(f);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           factor - the factor per entry: a number, or a tensor of the shape of the elements, (n)
//             for an interval and (r, c) for an interval matrix; nonnegative (Error::wrong_value),
//             another shape is Error::dimension_mismatch
//           f - the factor, a number, nonnegative (Error::wrong_value)
//
// Outputs:
//           R - the scaled interval with bounds (batch..., elem...)
//
// See also: center, half_width

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/enlarge.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/interval/private/priv_broadcastable.h"

#include <limits>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a factor fits the bounds: one number, or of the shape of the elements.
bool aux_fits(const Tensor &factor, const Interval &I) {
    return factor.numel() == 1 || priv_fits_elements(factor, I);
}

/// The bounds of the interval scaled by the factors (checked): c +- f r, with the unbounded
/// half-widths set.
std::pair<Tensor, Tensor> aux_enlarge(const Interval &I, const Tensor &factor) {
    const Tensor c = I.center(), r = I.half_width();
    const double kInf = std::numeric_limits<double>::infinity();
    const Tensor unbounded = r.equal(r.full_like(r.shape(), kInf));
    if (unbounded.multiply(factor.less(factor.ones_like())).max().item() != 0) {
        CORA_FAIL(Error::not_supported, "an unbounded interval needs a factor of at least 1");
    }
    const Tensor scaled = r.multiply(factor);
    const Tensor grows = unbounded.multiply(factor.greater(factor.ones_like()));
    const Tensor all = r.full_like(r.shape(), kInf);
    // scaling an unbounded half-width by 1 keeps the bound (its NaN center would spoil it)
    const Tensor keeps = unbounded.multiply(factor.equal(factor.ones_like()));
    const Tensor lower = Tensor::where(keeps, I.inf(), c - scaled);
    const Tensor upper = Tensor::where(keeps, I.sup(), c + scaled);
    return {Tensor::where(grows, -all, lower), Tensor::where(grows, all, upper)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::enlarge are wrong.
void aux_check_inputs(const Interval &self, const Tensor &factor) {
    if (!(aux_fits(factor, self))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the factor must be a number or of the shape of the elements " +
                      shape_text(self.elem_shape()) + ", got " + shape_text(factor.shape()));
    }
    if (!(!(factor.min().item() < 0))) {
        CORA_FAIL(Error::wrong_value, std::string("the factor must be nonnegative"));
    }
}

/// Raises if the inputs of Interval::enlarge are wrong.
void aux_check_inputs(double factor) {
    if (!(!(factor < 0))) {
        CORA_FAIL(Error::wrong_value,
                  "the factor must be nonnegative, got " + std::to_string(factor));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::enlarge(const Tensor &f) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, broadcast_operand(f));
    }

    // 1. factors with the axes of the elements
    const Tensor factor = broadcast_operand(f);

    // 2. the enlarged bounds
    auto [lo, hi] = aux_enlarge(*this, factor);
    // 3. the interval
    return with(std::move(lo), std::move(hi));
}

Interval Interval::enlarge(double factor) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(factor);
    }

    // 1. the enlarged bounds
    auto [lo, hi] = aux_enlarge(*this, inf_.full_like({1}, factor));
    // 2. the interval
    return with(std::move(lo), std::move(hi));
}

Set Interval::enlarge_impl(const Tensor &factor) const { return enlarge(factor); }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
