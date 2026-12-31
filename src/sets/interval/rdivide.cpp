// rdivide - the entrywise quotient with an interval or a number
//
// Three forms, each the hull of the quotients. I ./ d divides the bounds by the numbers d,
// [min(inf/d, sup/d), max(inf/d, sup/d)], and gives (-Inf, Inf) where d = 0. n ./ D with a
// denominator [a, b] is the hull of n/a and n/b; it is (-Inf, Inf) where a < 0 < b, the ray beyond
// n/a where b = 0 (CORA differs: docs/cora-differences.md), and 0 for n = 0. I ./ D is I .* (1 ./
// D). A denominator [0, 0] and a NaN quotient are Error::out_of_domain; operands of shapes that do
// not broadcast are Error::special_error.
//
// Syntax:
//           R = I.rdivide(denominator);
//           R = I.rdivide(D);
//           R = Interval::rdivide(numerator, D);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           denominator - the denominators d: numbers (batch..., elem...) that broadcast to the
//             bounds of I
//           D - the denominator, an interval whose bounds broadcast with those of I
//           numerator - the numerators n: one number, or numbers (batch..., elem...) of the shape
//             of the bounds of D
//
// Outputs:
//           R - the interval of the quotients, of the shape of the broadcast operands
//
// See also: divide, times

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@interval/rdivide.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"
#include "sets/interval/private/priv_broadcastable.h"
#include "sets/interval/private/priv_check_nan.h"
#include "sets/interval/private/priv_times.h"

#include <limits>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// A mask of x (1 where it holds): x compared with the number s.
Tensor aux_compare(const Tensor &x, Tensor::Binary op, double s) { return x.scalar_op(op, s); }

/// The number s with the shape of x.
Tensor aux_fill(const Tensor &x, double s) { return x.full_like(x.shape(), s); }

/// Whether the numbers n are one or have the shape of the elements of I.
bool aux_fits(const Tensor &n, const Interval &I) {
    return n.numel() == 1 || priv_fits_elements(n, I);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::rdivide are wrong.
void aux_check_inputs(const Tensor &inf, const Tensor &denominator) {
    if (!(priv_broadcastable(inf.shape(), denominator.shape()))) {
        CORA_FAIL(Error::special_error, "the input size is wrong, got the bounds " +
                                            shape_text(inf.shape()) + " and the denominator " +
                                            shape_text(denominator.shape()));
    }
}

/// Raises if the inputs of Interval::rdivide are wrong.
void aux_check_numerator(const Tensor &numerator, const Interval &denominator) {
    if (!(aux_fits(numerator, denominator))) {
        CORA_FAIL(Error::special_error,
                  "the input size is wrong, got the numerator " + shape_text(numerator.shape()) +
                      " and the denominator " + shape_text(denominator.inf().shape()));
    }
}

/// Raises if the inputs of Interval::rdivide are wrong.
void aux_check_inputs(const Tensor &inf, const Interval &denominator) {
    if (!(priv_broadcastable(inf.shape(), denominator.inf().shape()))) {
        CORA_FAIL(Error::special_error, "the input size is wrong, got " + shape_text(inf.shape()) +
                                            " and " + shape_text(denominator.inf().shape()));
    }
}


// Quotients ---------------------------------------------------------------------------------------

/// The bounds of n / [a, b] for the numbers n: the quotients at the ends, ordered, with the poles
/// of a denominator that touches or crosses 0. A denominator [0, 0] has no quotient; an algorithm
/// that cannot go on fails, checks or not.
std::pair<Tensor, Tensor> aux_quotient_bounds(const Tensor &numerator, const Tensor &a,
                                              const Tensor &b) {
    if (aux_compare(a, Tensor::Binary::equal, 0)
            .multiply(aux_compare(b, Tensor::Binary::equal, 0))
            .max()
            .item() != 0) {
        CORA_FAIL(Error::out_of_domain, "the denominator [0, 0] has no quotient");
    }
    const Tensor q1 = numerator.divide(b), q2 = numerator.divide(a);
    const Tensor positive = aux_compare(numerator, Tensor::Binary::greater, 0);
    const Tensor negative = aux_compare(numerator, Tensor::Binary::less, 0);
    const Tensor zero = aux_compare(numerator, Tensor::Binary::equal, 0);
    // a denominator across 0
    const Tensor crossing = aux_compare(a, Tensor::Binary::less, 0)
                                .multiply(aux_compare(b, Tensor::Binary::greater, 0));
    // sup = 0: n/x runs from n/inf to the infinity of the sign of -n
    const Tensor ends_at_zero = aux_compare(b, Tensor::Binary::equal, 0);
    Tensor lo = q1.minimum(q2), hi = q1.maximum(q2);
    lo = Tensor::where(ends_at_zero, Tensor::where(positive, aux_fill(lo, -kInf), q2), lo);
    hi = Tensor::where(ends_at_zero, Tensor::where(negative, aux_fill(hi, kInf), q2), hi);
    // 0 / x is 0 off the pole
    lo = Tensor::where(zero, aux_fill(lo, 0), lo);
    hi = Tensor::where(zero, aux_fill(hi, 0), hi);
    // a denominator across 0 gives the whole line
    lo = Tensor::where(crossing, aux_fill(lo, -kInf), lo);
    hi = Tensor::where(crossing, aux_fill(hi, kInf), hi);
    return {lo, hi};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Interval by numbers -----------------------------------------------------------------------------

Interval Interval::rdivide(const Tensor &d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(inf_, broadcast_operand(d));
    }

    // 1. divisors with the axes of the elements
    const Tensor denominator = broadcast_operand(d);

    // 2. empty
    if (is_empty()) {
        return *this;
    }
    // 3. the quotients
    const Tensor q1 = inf_.divide(denominator), q2 = sup_.divide(denominator);
    // 4. a zero denominator
    const Tensor zero = aux_compare(denominator, Tensor::Binary::equal, 0);
    // 5. lower bound
    const Tensor lo = Tensor::where(zero, aux_fill(q1, -kInf), q1.minimum(q2));
    // 6. upper bound
    const Tensor hi = Tensor::where(zero, aux_fill(q1, kInf), q1.maximum(q2));
    // 7. nan
    priv_check_nan(lo, hi, "inf ~= 0 && sup ~= 0");
    // 8. the quotient
    const auto [low, high] = priv_real_ends(lo, hi);
    return with(low, high);
}


// Numbers by interval -----------------------------------------------------------------------------

Interval Interval::rdivide(const Tensor &q, const Interval &denominator) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_numerator(denominator.broadcast_operand(q), denominator);
    }

    // 1. numerators with the axes of the elements
    const Tensor numerator = denominator.broadcast_operand(q);

    // 2. the ends of the denominator
    const Tensor &a = denominator.inf(), &b = denominator.sup();
    // 3. empty
    if (denominator.is_empty()) {
        return denominator;
    }
    // 4. the quotient bounds
    const auto [lo, hi] = aux_quotient_bounds(numerator, a, b);
    // 5. nan
    priv_check_nan(lo, hi, "inf ~= 0 && sup ~= 0");
    // 6. the quotient
    const auto [low, high] = priv_real_ends(lo, hi);
    return denominator.with(low, high);
}

Interval Interval::rdivide(const Interval &denominator) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(inf_, denominator);
    }

    // 1. empty
    if (is_empty()) {
        return *this;
    }
    // 2. an empty denominator
    if (denominator.is_empty()) {
        return denominator;
    }
    // 3. the reciprocal
    const Interval y = rdivide(denominator.inf().ones_like(), denominator);
    // 4. its product
    const auto [lo, hi] = priv_times(inf_, sup_, y.inf(), y.sup());
    // 5. nan
    priv_check_nan(lo, hi, "inf ~= 0 && sup ~= 0");
    // 6. the quotient
    const auto [low, high] = priv_real_ends(lo, hi);
    return with(low, high);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
